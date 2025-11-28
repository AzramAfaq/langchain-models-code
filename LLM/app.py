from  langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embeddings= GoogleGenerativeAIEmbeddings(

    model="gemini-embedding-001",  
    dimension=300
    )
document =[
    "Cricket is a popular bat-and-ball sport played between two teams of eleven players each on a large oval-shaped field.",
    "The game involves batting, bowling, and fielding, with the main objective being to score more runs than the opposing team.",
    "A cricket match is divided into innings where each team gets a turn to bat and bowl, with test matches lasting up to five days.",
    "Famous international cricket tournaments include the ICC Cricket World Cup, T20 World Cup, and the Ashes series between England and Australia.",
    "Cricket has three main formats: Test cricket, One Day Internationals, and T20 matches with different durations and strategies."
]

query = "Famous international cricket tournaments"

doc_embeddings = embeddings.embed_documents(document)
query_embedding = embeddings.embed_query(query)

similarities = cosine_similarity([query_embedding], doc_embeddings)
index,score=sorted(list(enumerate(similarities[0])), key=lambda x: x[1])[-1]
print(document[index], score)            
