from langchain_huggingface import HuggingFaceEmbeddings

emd= HuggingFaceEmbeddings(
    model_name='sentence-transformers/all-MiniLM-L6-v2' )

TEXT="HEY THIS IS AZRAM" # Example
result=emd.embed_query(TEXT)
print(result)