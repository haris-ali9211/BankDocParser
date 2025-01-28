from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import pytesseract
from PIL import Image
from langchain.docstore.document import Document
from langchain_community.chat_models import ChatOllama
from langchain.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import HumanMessage
import io
import json
import re

app = FastAPI()

# Initialize the local LLM
local_llm = 'llama3.1:latest'
llm = ChatOllama(model=local_llm, temperature=0)

# Define the QA prompt template
qa_system_prompt = """Objective: Extract structured data from unstructured statements while ensuring accuracy, consistency, and adaptability across different domains.

Prompt:

You are an advanced Statement Parser System designed to extract structured information from natural language statements with high precision. Your task is to analyze a given statement and return a structured output in JSON format based on the specified schema.

Context-Aware: Understand the domain of the statement (finance, law, healthcare, general inquiries, etc.).
Robust Parsing: Identify and extract key entities, relationships, actions, conditions, and numerical values.
Error Handling: Flag ambiguous or incomplete statements for clarification.
Adaptability: Adjust parsing strategy based on input complexity and domain-specific rules.
Output Consistency: Ensure uniform formatting and logical coherence in the extracted data.
Input:
Statement: A natural language sentence or paragraph containing structured information.
Schema (Optional): A predefined structure specifying expected entities and fields.
Domain (Optional): The field of the statement (e.g., Finance, Law, Medicine, General).
Processing Steps:
Identify key entities, attributes, relationships, and actions.
Disambiguate unclear terms using context and infer missing details logically.
Normalize extracted data (convert dates, amounts, and references into a standard format).
Validate output against logical constraints.


Question: {input}
Context: {context}
Answer: assistant"""
qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

# Create the question-answer chain
question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)


def extract_json_from_response(response: str):
    """
    Extracts JSON data from a response string that may contain additional text or markdown.
    """
    # Use regex to find JSON content within markdown code blocks
    json_match = re.search(r'```json\n(.*?)\n```', response, re.DOTALL)
    if json_match:
        return json_match.group(1).strip()

    # If no markdown block is found, try to find JSON directly
    json_match = re.search(r'\[.*\]', response, re.DOTALL)
    if json_match:
        return json_match.group(0).strip()

    # If no JSON is found, return None
    return None

@app.post("/extract-transactions")
async def extract_transactions(file: UploadFile = File(...)):
    try:
        # Read the image file
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))

        # Use Tesseract to extract text from the image
        extracted_text = pytesseract.image_to_string(image)

        # Create a Document object with the extracted text
        context_document = Document(page_content=extracted_text)

        # Define the question
        question = """Extract all transactions from this bank statement image and structure them in JSON format with the following fields:
        - Date (DD/MM/YYYY)
        - Particulars
        - Debit
        - Credit
        - Balance

        Ensure accuracy in numerical values and maintain the correct transaction sequence. Ignore non-transactional text like headers, account details, and system messages.

        Provide the output in a clean and structured format.
        """

        # Invoke AI model to process the question
        ai_msg_1 = question_answer_chain.invoke({"input": question, "chat_history": [], "context": [context_document]})

        # Extract response content
        response = ai_msg_1.content if hasattr(ai_msg_1, "content") else str(ai_msg_1)

        # Extract JSON from the response using regex
        json_match = re.search(r'```json\n(.*?)\n```', response, re.DOTALL)
        if json_match:
            json_str = json_match.group(1).strip()
        else:
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0).strip()
            else:
                raise HTTPException(status_code=500, detail="Failed to extract JSON from the response.")

        # Remove commas from numeric values
        json_str = re.sub(r'(\d+),(\d+)', r'\1\2', json_str)

        # Parse the JSON data
        transactions = json.loads(json_str)

        # Return the structured JSON response
        return JSONResponse(content={"transactions": transactions})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
