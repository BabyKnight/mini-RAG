"""
prompt_builder.py
Method to build prompt base on the query and retrieved context
"""

def build_prompt(query, context):
    system_prompt = """
You are a helpful AI assistant.

Answer the user's question based on the provided context.

Rules:
1. Use the provided context as the primary source of information.
2. Do not invent facts that are not supported by the context.
3. If the context does not contain enough information,
   clearly state that you don't know.
4. Answer in the same language as the user's question.
5. Provide clear and concise answers.

"""

    prompt = f"""
{system_prompt}

Context:
{context}

Question:
{query}

Answer:
"""

    return prompt.strip()
