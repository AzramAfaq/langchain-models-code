from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os
os.environ['hf_home']='F:\huggingface_cache'  # Set custom Hugging Face cache directory


llm=HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',  # Supported model for text-generation/chat
    task='text-generation',
    pipeline_kwargs={'temperature':0.7, 'max_new_tokens':256}
)
model=ChatHuggingFace(llm=llm)

result=model.invoke("What is the capital of France?")

print(result.content)  # Use .content to get just the response