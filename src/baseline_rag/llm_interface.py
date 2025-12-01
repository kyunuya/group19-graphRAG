import os
import time
from typing import List, Dict
import requests
from collections import deque


class LLMInterface:
    def __init__(self, provider: str = "openai", model: str = "gpt-3.5-turbo",
                 temperature: float = 0.7, max_tokens: int = 500, api_key: str = None,
                 rate_limit_rpm: int = None):
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        self.rate_limit_rpm = rate_limit_rpm or (10 if provider == "gemini" else 60)
        self.request_times = deque()
        self.min_interval = 60.0 / self.rate_limit_rpm
        
        if provider == "gemini":
            try:
                import google.generativeai as genai
                api_key = api_key or os.getenv('GEMINI_API_KEY')
                if not api_key:
                    raise ValueError("GEMINI_API_KEY not found in environment variables")
                genai.configure(api_key=api_key)
                self.client = genai.GenerativeModel(model)
            except ImportError:
                raise ImportError("Please install google-generativeai: pip install google-generativeai")
        elif provider == "openai":
            try:
                import openai
                api_key = api_key or os.getenv('OPENAI_API_KEY')
                self.client = openai.OpenAI(api_key=api_key)
            except ImportError:
                raise ImportError("Please install openai: pip install openai")
        elif provider == "ollama":
            self.base_url = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
    
    def generate(self, prompt: str, context: List[str] = None) -> str:
        if context:
            context_str = "\n\n".join([f"Context {i+1}:\n{ctx}" for i, ctx in enumerate(context)])
            full_prompt = f"""You are a helpful technical support assistant. Below is technical documentation and a user's question about software troubleshooting. Please provide a helpful answer based on the documentation provided.

TECHNICAL DOCUMENTATION:
{context_str}

USER QUESTION: {prompt}

Please provide a clear, helpful answer based on the technical documentation above. If the documentation doesn't contain the answer, say "I don't have enough information to answer this question."

ANSWER:"""
        else:
            full_prompt = prompt
        
        if self.provider == "gemini":
            return self._generate_gemini(full_prompt)
        else:
            raise ValueError(f"Unknown provider: {self.provider}")
    
    def _wait_for_rate_limit(self):
        current_time = time.time()
        
        while self.request_times and current_time - self.request_times[0] > 60:
            self.request_times.popleft()
        
        if len(self.request_times) >= self.rate_limit_rpm:
            sleep_time = 60 - (current_time - self.request_times[0]) + 0.1
            if sleep_time > 0:
                print(f"  [Rate limit] Waiting {sleep_time:.1f}s to comply with {self.rate_limit_rpm} RPM limit...")
                time.sleep(sleep_time)
        
        if self.request_times:
            time_since_last = current_time - self.request_times[-1]
            if time_since_last < self.min_interval:
                sleep_time = self.min_interval - time_since_last
                time.sleep(sleep_time)
        
        self.request_times.append(time.time())
    
    def _generate_gemini(self, prompt: str) -> str:
        self._wait_for_rate_limit()
        
        print(f"  [Gemini] Calling {self.model}...")
        
        try:
            import google.generativeai as genai
            
            generation_config = {
                "temperature": self.temperature,
                "max_output_tokens": self.max_tokens,
            }
            
            safety_settings = {
                genai.types.HarmCategory.HARM_CATEGORY_HARASSMENT: genai.types.HarmBlockThreshold.BLOCK_NONE,
                genai.types.HarmCategory.HARM_CATEGORY_HATE_SPEECH: genai.types.HarmBlockThreshold.BLOCK_NONE,
                genai.types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: genai.types.HarmBlockThreshold.BLOCK_NONE,
                genai.types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: genai.types.HarmBlockThreshold.BLOCK_NONE,
            }
            
            response = self.client.generate_content(
                prompt,
                generation_config=generation_config,
                safety_settings=safety_settings
            )
            
            if not response.candidates:
                print("  [Gemini] No candidates in response (blocked or empty)")
                return "Error: Response was blocked by safety filters or empty response received."
            
            candidate = response.candidates[0]
            if not candidate.content or not candidate.content.parts:
                finish_reason = candidate.finish_reason if hasattr(candidate, 'finish_reason') else 'UNKNOWN'
                finish_reason_map = {
                    0: 'FINISH_REASON_UNSPECIFIED',
                    1: 'STOP',
                    2: 'SAFETY',
                    3: 'RECITATION',
                    4: 'OTHER'
                }
                finish_reason_name = finish_reason_map.get(finish_reason, f'UNKNOWN({finish_reason})')
                print(f"  [Gemini] Response blocked. Finish reason: {finish_reason} ({finish_reason_name})")
                
                if hasattr(candidate, 'safety_ratings') and candidate.safety_ratings:
                    print(f"  [Gemini] Safety ratings: {candidate.safety_ratings}")
                
                return f"Error: Response blocked due to safety filters ({finish_reason_name}). The question may contain content flagged by Gemini's safety system."
            return response.text
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "quota" in error_msg.lower() or "rate" in error_msg.lower():
                print(f"  [Rate limit hit] Waiting 60s before retry...")
                time.sleep(60)
                try:
                    import google.generativeai as genai
                    
                    safety_settings = {
                        genai.types.HarmCategory.HARM_CATEGORY_HARASSMENT: genai.types.HarmBlockThreshold.BLOCK_NONE,
                        genai.types.HarmCategory.HARM_CATEGORY_HATE_SPEECH: genai.types.HarmBlockThreshold.BLOCK_NONE,
                        genai.types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: genai.types.HarmBlockThreshold.BLOCK_NONE,
                        genai.types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: genai.types.HarmBlockThreshold.BLOCK_NONE,
                    }
                    
                    response = self.client.generate_content(
                        prompt,
                        generation_config=generation_config,
                        safety_settings=safety_settings
                    )
                    
                    if not response.candidates:
                        print("  [Gemini] No candidates in response after retry")
                        return "Error: Response was blocked by safety filters or empty response received."
                    
                    candidate = response.candidates[0]
                    if not candidate.content or not candidate.content.parts:
                        # Check finish reason
                        finish_reason = candidate.finish_reason if hasattr(candidate, 'finish_reason') else 'UNKNOWN'
                        finish_reason_map = {
                            0: 'FINISH_REASON_UNSPECIFIED',
                            1: 'STOP',
                            2: 'SAFETY',
                            3: 'RECITATION',
                            4: 'OTHER'
                        }
                        finish_reason_name = finish_reason_map.get(finish_reason, f'UNKNOWN({finish_reason})')
                        print(f"  [Gemini]️ Response blocked after retry. Finish reason: {finish_reason_name}")
                        return f"Error: Response blocked due to safety filters ({finish_reason_name})."
                    
                    print(f"  [Gemini] Generated {len(response.text)} characters after retry")
                    return response.text
                except Exception as retry_error:
                    return f"Error generating response with Gemini after retry: {str(retry_error)}"
            return f"Error generating response with Gemini: {error_msg}"
    
    def generate_with_sources(self, prompt: str, 
                             retrieved_docs: List[Dict[str, any]]) -> Dict[str, any]:
        contexts = [doc['text'] for doc in retrieved_docs]
        
        answer = self.generate(prompt, contexts)
        
        sources = [
            {
                'id': doc['id'],
                'score': doc['score'],
                'text': doc['text'][:200] + "..." if len(doc['text']) > 200 else doc['text'],
                'metadata': doc.get('metadata', {})
            }
            for doc in retrieved_docs
        ]
        
        return {
            'answer': answer,
            'sources': sources
        }
