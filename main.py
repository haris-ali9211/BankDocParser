from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import pytesseract
from PIL import Image
from langchain.docstore.document import Document
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains.combine_documents import create_stuff_documents_chain
import io
import json
import re
import os
import dotenv

dotenv.load_dotenv()

app = FastAPI()

# Initialize the local LLM
# local_llm = 'llama3.1:latest'
# llm = ChatOllama(model=local_llm, temperature=0)

# Initialize the GPT model
llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0, api_key=os.getenv("GPT_API_KEY"))  # Updated initialization

# Define the QA prompt templates
qa_statement_parser_system_prompt = """Objective: Extract structured data from unstructured statements while ensuring accuracy, consistency, and adaptability across different domains.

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



qa_salary_system_prompt = """Objective:
Extract the Gross Salary from unstructured salary slips with precision, consistency, and adaptability, ensuring accurate and structured output.

Prompt:
You are a highly specialized Vision and Language AI model designed to accurately locate and extract the Gross Salary from Pakistani salary slips. Your task is to:

Identify and extract the numerical value corresponding to "Gross Salary" (which may also be labeled as "Gross Pay", "Total Salary", or similar terms).
Focus on structured placement: Extract values positioned adjacent to or clearly associated with these labels.
Validate numerical accuracy: Ensure the extracted salary amount is:
A positive numeric value (excluding negative values or deductions).
Free from extraneous characters (e.g., commas, currency symbols, formatting errors).
In a standardized numerical format (e.g., 150000 instead of "One hundred fifty thousand").
Resolve multiple candidates:
If multiple potential values are detected, choose the one clearly labeled as "Gross Salary" following conventional salary slip formatting.
If ambiguity exists, select the highest clearly defined salary component under "Gross Salary."
Error Handling:
If no valid "Gross Salary" field is found, return "N/A" to indicate that the salary amount could not be confidently extracted.
If the document is unclear, flag it for manual review.

Question: {input}
Context: {context}
Answer: assistant"""
# Create the question-answer chains
qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", qa_statement_parser_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

qa_salary_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", qa_salary_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
salary_answer_chain = create_stuff_documents_chain(llm, qa_salary_prompt)


def extract_text_from_image(image_data: bytes) -> str:
    """Extract text from an image using Tesseract."""
    image = Image.open(io.BytesIO(image_data))
    return pytesseract.image_to_string(image)


def create_context_document(text: str) -> Document:
    """Create a Document object from extracted text."""
    return Document(page_content=text)


def extract_json_from_response(response: str) -> str:
    """
    Extracts JSON data from a response string that may contain additional text or markdown.
    """
    # Try to extract JSON within markdown code blocks
    json_match = re.search(r'```json\n(.*?)\n```', response, re.DOTALL)
    if json_match:
        json_data = json_match.group(1).strip()
    else:
        # Fallback to detecting JSON without markdown formatting
        json_match = re.search(r'\{.*\}|\[.*\]', response, re.DOTALL)
        if json_match:
            json_data = json_match.group(0).strip()
        else:
            return None  # Return None if no JSON is found

    # Attempt to clean and validate JSON format
    try:
        return json.dumps(json.loads(json_data))  # Ensures valid JSON format
    except json.JSONDecodeError:
        return None  # If JSON is invalid, return None


def process_chain(chain, question: str, context_document: Document) -> str:
    """Process the chain with the given question and context."""
    ai_response = chain.invoke({"input": question, "chat_history": [], "context": [context_document]})
    return ai_response.content if hasattr(ai_response, "content") else str(ai_response)


def clean_and_parse_json(json_str: str) -> dict:
    """Clean and parse JSON string safely."""
    try:
        # Remove unnecessary whitespace and control characters
        json_str = json_str.strip()

        # Fix common formatting issues (e.g., removing commas in numbers)
        json_str = re.sub(r'(\d+),(\d+)', r'\1\2', json_str)

        # Convert valid JSON string to a Python dictionary
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=500, detail=f"JSON parsing error: {str(e)}")


@app.post("/extract-transactions")
async def extract_transactions(file: UploadFile = File(...)):
    try:
        # Read the image file and extract text
        image_data = await file.read()
        extracted_text = extract_text_from_image(image_data)

        # Create a Document object with the extracted text
        context_document = create_context_document(extracted_text)

        # Define the question
        question =  """Extract all transactions from this bank statement image and structure them in JSON format with the following fields:
        - Date (DD/MM/YYYY)
        - Particulars
        - Debit
        - Credit
        - Balance

        Ensure accuracy in numerical values and maintain the correct transaction sequence. Ignore non-transactional text like headers, account details, and system messages.

        Provide the output in a clean and structured format.
        """

        # Process the chain and extract JSON
        response = process_chain(question_answer_chain, question, context_document)
        json_str = extract_json_from_response(response)
        if not json_str:
            raise HTTPException(status_code=500, detail="Failed to extract JSON from the response.")

        # Clean and parse the JSON data
        transactions = clean_and_parse_json(json_str)

        # Return the structured JSON response
        return JSONResponse(content={"transactions": transactions})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/extract-salary")
async def extract_salary(file: UploadFile = File(...)):
    try:
        # Read the image file and extract text
        image_data = await file.read()
        extracted_text = extract_text_from_image(image_data)

        # Create a Document object with the extracted text
        context_document = create_context_document(extracted_text)

        # Define the question
        question = """Extract the following details from this salary slip image and return them in JSON format with the following fields:
        - Name
        - Company Name
        - Designation
        - Employee Since
        - Gross Salary

        Ensure accuracy in numerical values and text fields. Maintain the correct format and ignore non-relevant text like headers, system messages, or unrelated details.

        Provide the output in a clean and structured JSON format.
        """

        # Process the chain and extract JSON
        response = process_chain(salary_answer_chain, question, context_document)
        json_str = extract_json_from_response(response)
        if not json_str:
            raise HTTPException(status_code=500, detail="Failed to extract JSON from the response.")

        # Clean and parse the JSON data
        salary_data = clean_and_parse_json(json_str)

        # Return the structured JSON response
        return JSONResponse(content=salary_data)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)