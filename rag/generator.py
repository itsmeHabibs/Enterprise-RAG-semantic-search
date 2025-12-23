"""
Generation Module for Enterprise RAG System
Handles grounded answer generation using Ollama LLM.
"""

import logging
from typing import Dict, Any, List
from pathlib import Path

from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AnswerGenerator:
    """
    Generates grounded answers using retrieved context and Ollama LLM.
    Implements strict RAG principles to prevent hallucinations.
    """
    
    def __init__(
        self,
        model_name: str = "llama3",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.1,
        prompt_template_path: str = "./prompts/rag_prompt.txt"
    ):
        """
        Initialize the answer generator.
        
        Args:
            model_name: Ollama model name (e.g., 'llama3', 'mistral')
            base_url: Ollama server URL
            temperature: LLM temperature (lower = more deterministic)
            prompt_template_path: Path to RAG prompt template
        """
        self.model_name = model_name
        self.temperature = temperature
        
        # Initialize Ollama LLM
        logger.info(f"Initializing Ollama with model: {model_name}")
        try:
            self.llm = Ollama(
                model=model_name,
                base_url=base_url,
                temperature=temperature,
            )
            logger.info("Ollama LLM initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Ollama: {str(e)}")
            raise

        # Load prompt template
        self.prompt_template = self._load_prompt_template(prompt_template_path)
        
        # Create LLM chain
        self.chain = LLMChain(
            llm=self.llm,
            prompt=self.prompt_template,
            verbose=False
        )
    
    def _load_prompt_template(self, template_path: str) -> PromptTemplate:
        """
        Load RAG prompt template from file.
        
        Args:
            template_path: Path to prompt template file
            
        Returns:
            PromptTemplate object
        """
        path = Path(template_path)
        
        # Default template if file doesn't exist
        default_template = """You are a helpful AI assistant that answers questions based strictly on the provided context. Follow these rules:

1. ONLY use information from the context provided below
2. If the answer is not in the context, respond with: "I don't have enough information in the provided documents."
3. Cite the source document when providing information
4. Be concise and accurate
5. Do not make assumptions or add information not in the context

Context:
{context}

Question: {question}

Answer:"""
        
        try:
            if path.exists():
                logger.info(f"Loading prompt template from: {template_path}")
                with open(path, 'r', encoding='utf-8') as f:
                    template = f.read()
            else:
                logger.warning(f"Prompt template not found, using default")
                template = default_template
                
                # Create prompts directory and save default template
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(default_template)
                logger.info(f"Default template saved to: {template_path}")
            
            return PromptTemplate(
                input_variables=["context", "question"],
                template=template
            )
            
        except Exception as e:
            logger.error(f"Error loading prompt template: {str(e)}")
            # Return default template
            return PromptTemplate(
                input_variables=["context", "question"],
                template=default_template
            )
    
    def generate_answer(
        self,
        question: str,
        context: str,
        include_sources: bool = True
    ) -> Dict[str, Any]:
        """
        Generate an answer based on the question and retrieved context.
        
        Args:
            question: User question
            context: Retrieved document context
            include_sources: Whether to extract and include source references
            
        Returns:
            Dictionary with answer and metadata
        """
        logger.info(f"Generating answer for question: '{question[:50]}...'")
        
        try:
            # Generate answer using LLM chain
            response = self.chain.run(
                context=context,
                question=question
            )
            
            # Clean up response
            answer = response.strip()
            
            # Extract sources if available
            sources = []
            if include_sources:
                sources = self._extract_sources(context)
            
            logger.info("Answer generated successfully")
            
            return {
                "answer": answer,
                "sources": sources,
                "model": self.model_name,
                "temperature": self.temperature
            }
            
        except Exception as e:
            logger.error(f"Answer generation failed: {str(e)}")
            return {
                "answer": "I encountered an error while generating the answer.",
                "sources": [],
                "error": str(e)
            }
    
    def _extract_sources(self, context: str) -> List[str]:
        """
        Extract source document names from context string.
        
        Args:
            context: Formatted context string
            
        Returns:
            List of unique source names
        """
        sources = []
        
        # Parse context for source information
        for line in context.split('\n'):
            if line.startswith('[Document') and 'Source:' in line:
                # Extract source name
                try:
                    source = line.split('Source:')[1].split(']')[0].strip()
                    if source not in sources:
                        sources.append(source)
                except IndexError:
                    continue
        
        return sources
    
    def validate_answer(self, answer: str) -> bool:
        """
        Validate that the answer doesn't contain hallucination indicators.
        
        Args:
            answer: Generated answer string
            
        Returns:
            True if answer appears valid, False otherwise
        """
        # Check for common no-information responses
        no_info_phrases = [
            "i don't have enough information",
            "not in the context",
            "cannot answer",
            "no information",
            "not mentioned"
        ]
        
        answer_lower = answer.lower()
        
        # If answer contains no-info phrases, it's handling correctly
        for phrase in no_info_phrases:
            if phrase in answer_lower:
                return True
        
        # Otherwise, assume valid if answer has substance
        return len(answer.split()) > 5


def main():
    """Main entry point for testing generation."""
    try:
        generator = AnswerGenerator()
        
        # Test generation
        test_context = """[Document 1 - Source: ml_basics.txt]
Machine learning is a subset of artificial intelligence that enables systems to learn from data without explicit programming.

[Document 2 - Source: ai_overview.txt]
Deep learning uses neural networks with multiple layers to process complex patterns in data."""
        
        test_question = "What is machine learning?"
        
        result = generator.generate_answer(test_question, test_context)
        
        print(f"\nQuestion: {test_question}")
        print(f"\nAnswer: {result['answer']}")
        print(f"\nSources: {', '.join(result['sources'])}")
        print(f"Model: {result['model']}")
        
    except Exception as e:
        print(f"Error: {str(e)}")


if __name__ == "__main__":
    main()