from langchain_openai import OpenAIEmbeddings

def get_embedding_function():
    # embeddings = BedrockEmbeddings(
    #     credentials_profile_name="default", region_name="us-east-1"
    # )
    embeddings = OpenAIEmbeddings(
        model="Qwen3-Embedding-8B-Q8_0",  # Router loads this automatically
        api_key="not-needed",
        base_url="http://127.0.0.1:9931/v1"
    )
    return embeddings
