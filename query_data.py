import argparse
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

from get_embedding_function import get_embedding_function
import json, os
from testing import slugify
from openai import OpenAI
from dotenv import load_dotenv


CHROMA_PATH = "chroma"
PARENT_DIR = "parent_store"
PROMPT_TEMPLATE = """  
Answer the question based on the following context:

{context}

---

Use the above context to help you answer the question: {question}
"""
load_dotenv()

api_key = os.getenv("API_KEY")
base_url = os.getenv("BASE_URL")


def main():
    # Create CLI.
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text
    query_rag(query_text)

def retrieve_small_to_big(query, db, k=5):
    retrieved_children = db.similarity_search(query, k=k)

    seen = {
        "parents":{},
        "children":[]
    }
    for child in retrieved_children:
        parent_id = child.metadata["heading"]
        seen["children"].append(child)
        if parent_id not in seen["parents"].keys():          # dedupe: multiple children, same parent
            seen["parents"][parent_id] = load_parent(slugify(parent_id))

    return seen

def load_parent(header):
    with open(os.path.join(PARENT_DIR, f"{header}.json")) as f:
        data = json.load(f)
    return data["content"]

def query_rag(query_text: str):
    # Prepare the DB.
    embedding_function = get_embedding_function()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # Search the DB.
    results = retrieve_small_to_big(query_text, db, 10)
    parent_values = list(results["parents"].values())
    children = results["children"]

    print("Parents: ", parent_values)
    print("children: ",children)

    context_text = "\n\n---\n\n".join(parent_values)
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    print(prompt)

    # model = Ollama(
    #     model="qwen3.5:9b",
    #     num_ctx=8192,
    #     temperature=0.2,
    #     top_p=0.1
    #
    # )
    # response_text = model.invoke(prompt)

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                ]
            }
        ],
        stream=False,
        reasoning_effort="high",
        extra_body={
            "thinking": {
                "type": "enabled"
            }
        }
    )

    response_text = response.choices[0].message.content

    sources = [doc.metadata.get("id", None) for doc in children]
    formatted_response = f"Response: {response_text}\nSources: {sources}"
    print(formatted_response)
    return response_text


if __name__ == "__main__":
    main()
