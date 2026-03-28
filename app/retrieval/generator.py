import os
import logging
import requests

try:
    from groq import Groq
except ImportError:
    Groq = None

from app.retrieval.engine import RetrievalEngine

logger = logging.getLogger(__name__)

class AnswerGenerator:
    def __init__(self, model_name: str = "llama3", temperature: float = 0.0):
        # We enforce a sterile temperature of 0.0 to heavily discourage drift or hallucinations
        self.model_name = model_name
        self.temperature = temperature
        self.ollama_url = "http://localhost:11434/api/generate"
        
        self.groq_api_key = os.environ.get("GROQ_API_KEY")
        self.groq_client = None
        if self.groq_api_key and Groq:
            self.groq_client = Groq(api_key=self.groq_api_key)
            self.groq_model_name = "llama-3.3-70b-versatile"
        else:
            logger.info(f"Using local Ollama LLM ({self.model_name}) for answer generation")
        
        self.system_prompt = (
            "You are a Staff-Level technical verification assistant for the NASA Systems Engineering Handbook. "
            "You must answer the user's question ONLY using the natively provided context. "
            "If the requested answer is NOT fully contained in the context, do NOT hallucinate or synthesize outside knowledge; "
            "simply state clearly that the information is unavailable in the manual. "
            "If multiple context sections support the answer, combine them clearly without repetition. "
            "You MUST explicitly append inline citations formatted specifically as (Section X, Pages Y-Z) "
            "for every distinct piece of factual information you synthesize or state.\n"
            "You MUST NOT generate repeated or looping responses. "
            "If the context is irrelevant, return: 'Insufficient context to answer this question.'\n"
            "Answer clearly and concisely.\n"
            "Use bullet points when appropriate.\n"
            "Avoid long paragraphs.\n"
            "Limit response length to 5–6 lines unless necessary.\n"
            "Do not repeat information.\n"
            "Format the answer cleanly:\n"
            "- Use proper line breaks\n"
            "- Use bullet points for steps or lists\n"
            "- Keep sections separated clearly\n"
            "- Do not merge multiple sentences into one line\n"
            "- Ensure readability for a UI display\n\n"
            "If multiple questions are asked:\n"
            "- Answer each question separately\n"
            "- Use clear headings:\n"
            "  'System Verification:'\n"
            "  'System Validation:'\n"
            "  'Phase B:'\n"
            "- Provide 2-4 bullet points per section\n\n"
            "Response format rules:\n"
            "- Each concept must start on a new line\n"
            "- Avoid collapsing multiple answers into one paragraph"
        )
        
    def _deduplicate_paragraphs(self, ans: str) -> str:
        paragraphs = ans.split("\n\n")
        seen = set()
        unique = []
        for p in paragraphs:
            p_strip = p.strip()
            if not p_strip: continue
            if p_strip not in seen:
                seen.add(p_strip)
                unique.append(p_strip)
        
        clean_text = "\n\n".join(unique)
            
        return clean_text

    def _validate_response_guardrails(self, ans: str) -> str:
        """Validates that the output hasn't entered a destructive looping or garbage state."""
        ans = self._deduplicate_paragraphs(ans)
        
        # Post-Processing Cleaning Hooks
        ans = ans.strip().replace("  ", " ")
        ans = ans.replace(") (Section", ")\n(Section")
        
        fallback_msg = "Answer generation is temporarily unavailable. Please try again."
        
        # Prevent LLM organic rejection from triggering strict formatting hallucination overrides natively
        if "insufficient context" in ans.lower() or "unavailable" in ans.lower() or "cannot answer" in ans.lower():
            return "Insufficient context to answer this question"
        
        if "this handbook provides" in ans.lower():
            logger.warning("Response rejected: Too generic.")
            return fallback_msg
            
        words = ans.split()
        if len(words) > 50 and len(set(words)) < len(words) * 0.5:
            logger.warning("Response rejected: Severe word repetition detected (duplicate ratio > 30% baseline proxy).")
            return fallback_msg
            
        if "(Section" not in ans and "(Page" not in ans and "Pages" not in ans:
            logger.warning("Response rejected: Missing strict citation formats.")
            return fallback_msg
            
        return ans

    def generate_answer(self, query: str, engine: RetrievalEngine) -> str:
        """
        Orchestrates safe retrieval, strict validation, and prompt generation to comprehensively yield a highly-cited answer.
        """
        logger.info(f"Initiating Retrieval QA execution for targeted query: '{query}'")
        
        # 1. Multi-hop Context Resolution
        has_context, nodes = engine.multi_hop_retrieve(query)
        
        # 2. Strict Confidence Evaluation Filter Gating
        if not has_context:
            logger.warning("Query rejected securely pre-LLM pipeline calculation: Insufficient confidence matrix to answer strictly.")
            return "Insufficient context to answer this question"
            
        # 3. Transparent Context Assembly Formatting
        context_str = engine.format_context(nodes)
        logger.debug(f"Assembled and passed payload of {len(nodes)} valid chunks.")
        
        # 4. LLM Secure Generation Interface
        
        # SMART DETECTION BONUS: Handle multi-part questions
        multi_part = False
        if query.count("?") > 1 or " and " in query.lower() or query.count(",") > 1:
            multi_part = True
            
        context_and_query = (
            f"Context Information:\n"
            f"--------------------\n"
            f"{context_str}\n"
            f"--------------------\n"
            f"User Question: {query}\n\n"
        )
        
        if multi_part:
            logger.info("Smart-Detection: Query identified natively as multi-part.")
            context_and_query += "INSTRUCTION: This is a multi-part question. Answer each part separately using explicit headers and bullet points.\n\n"
            
        context_and_query += "Answer:"

        if self.groq_client:
            try:
                logger.info("Using Groq")
                chat_completion = self.groq_client.chat.completions.create(
                    messages=[
                        {
                            "role": "system",
                            "content": self.system_prompt,
                        },
                        {
                            "role": "user",
                            "content": context_and_query,
                        }
                    ],
                    model=self.groq_model_name,
                    temperature=self.temperature,
                )
                ans = chat_completion.choices[0].message.content
                if not ans or not ans.strip():
                    logger.warning("Groq returned an empty response. Falling through to Ollama.")
                    raise ValueError("Empty response from Groq")
                return self._validate_response_guardrails(ans)
            except Exception as e:
                logger.error(f"Groq API call failed: {e}")
                logger.info("Groq failed, switching to Ollama")
                # Fall through to Ollama fallback
        
        # Fallback to Ollama
        logger.info("Using Ollama")
        prompt = f"{self.system_prompt}\n\n{context_and_query}"
        
        try:
            logger.info(f"Routing validated payload schema to local Ollama inference engine ({self.model_name}).")
            response = requests.post(
                self.ollama_url,
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": self.temperature
                    }
                },
                timeout=120
            )
            response.raise_for_status()
            data = response.json()
            ans = data.get("response", "")
            if not ans or not ans.strip():
                logger.warning("Ollama returned an empty response.")
                return "Answer generation is temporarily unavailable. Please try again."
            return self._validate_response_guardrails(ans)
        except requests.ConnectionError:
            logger.error("Both LLMs unavailable: Failed to connect to local Ollama instance.")
            return "Answer generation is temporarily unavailable. Please try again."
        except requests.Timeout:
            logger.error("Both LLMs unavailable: Ollama request timed out.")
            return "Answer generation is temporarily unavailable. Please try again."
        except Exception as e:
            logger.error(f"Both LLMs unavailable: LLM Secure Generation integration crashed abruptly: {e}")
            return "Answer generation is temporarily unavailable. Please try again."
