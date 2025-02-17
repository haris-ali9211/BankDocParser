from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import pytesseract
from PIL import Image
from fastapi.middleware.cors import CORSMiddleware
from langchain.docstore.document import Document
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains.combine_documents import create_stuff_documents_chain
import io
import json
import re
import os
import dotenv
import pdfplumber
from pdf2image import convert_from_bytes

# Load environment variables
dotenv.load_dotenv()

# Initialize FastAPI app
app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Load API Key
GPT_API_KEY = os.getenv("GPT_API_KEY")
if not GPT_API_KEY:
    raise ValueError("Missing GPT API Key in environment variables.")

# Initialize GPT model
llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0, api_key=GPT_API_KEY)

# Define the QA prompt templates
qa_statement_parser_system_prompt = """Objective: Extract structured data from unstructured bank statements while ensuring accuracy, consistency, and adaptability.

Prompt:

You are an advanced Bank Statement Parser System designed to extract structured information from natural language bank statements with high precision. Your task is to analyze a given bank statement and return a structured output in JSON format based on the specified schema.

Context-Aware: Understand the domain of the statement (e.g., banking, finance).
Robust Parsing: Identify and extract key entities, relationships, actions, and numerical values.
Error Handling: Flag ambiguous or incomplete statements for clarification.
Adaptability: Adjust parsing strategy based on input complexity and domain-specific rules.
Output Consistency: Ensure uniform formatting and logical coherence in the extracted data.

Input:
Statement: A natural language bank statement containing structured information.
Schema (Optional): A predefined structure specifying expected entities and fields.
Domain (Optional): The field of the statement (e.g., Banking, Finance).

Processing Steps:
1. Identify and extract the following fields:
   - Account Title
   - Account Number
   - Statement Duration
   - Average Balance
2. Extract all transactions with the following fields:
   - Date (DD/MM/YYYY)
   - Particulars
   - Debit
   - Credit
   - Balance
3. Ignore non-transactional text and maintain transaction sequence.
4. Normalize extracted data (convert dates, amounts, and references into a standard format).
5. Validate output against logical constraints.
6. If `Debit` or `Credit` is `"0.0"`, `"N/A"`, or an empty value, set it to `null` in the JSON output.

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

qa_aof_system_prompt = """You are an advanced data extraction assistant specialized in processing bank account-opening forms (AOFs). The form contains typed (computer-printed) field names and user-provided responses, which may be handwritten text or indicated by a ticked checkbox. Parse the form image and return only a structured JSON object with key-value pairs, where each key is the exact typed field name and each value is the corresponding user-provided response. For handwritten text, extract the content accurately and replace any unclear or illegible characters with '?'. For ticked checkboxes, identify all selected options and return the nearby printed label as the value; if multiple checkboxes are ticked for the same field, return all selected values as a list. Preserve the exact wording and structure of the form, without inferring or assuming missing data. Provide no additional explanations, metadata, or formatting beyond the JSON output.

Question: {input}
Context: {context}
Answer: assistant

"""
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

qa_aof_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", qa_aof_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

# Create document processing chains
question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
salary_answer_chain = create_stuff_documents_chain(llm, qa_salary_prompt)
aof_answer_chain = create_stuff_documents_chain(llm, qa_aof_prompt)


def extract_text_from_image(image_data: bytes) -> str:
    """Extracts text from an image using Tesseract OCR."""
    try:
        image = Image.open(io.BytesIO(image_data)).convert("L")  # Convert to grayscale
        return pytesseract.image_to_string(image)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image processing error: {str(e)}")


def extract_text_from_pdf(pdf_data: bytes) -> str:
    """Extracts text from a PDF using pdfplumber, with OCR fallback."""
    text = ""

    try:
        with pdfplumber.open(io.BytesIO(pdf_data)) as pdf:
            for page in pdf.pages:
                extracted_text = page.extract_text()
                if extracted_text:
                    text += extracted_text + "\n"

        # If no text is extracted, fallback to OCR
        if not text.strip():
            images = convert_from_bytes(pdf_data)
            text = "\n".join(pytesseract.image_to_string(image.convert("L")) for image in images)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF processing error: {str(e)}")

    if not text.strip():
        raise HTTPException(status_code=500, detail="Failed to extract text from PDF.")

    return text.strip()


def create_context_document(text: str) -> Document:
    """Creates a Document object from extracted text."""
    return Document(page_content=text)


def extract_json_from_response(response: str) -> dict:
    """Extracts and validates JSON data from a response string."""
    try:
        json_match = re.search(r'```json\n(.*?)\n```', response, re.DOTALL)
        json_str = json_match.group(1).strip() if json_match else response.strip()

        # Validate and return JSON
        return json.loads(json_str)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Invalid JSON format in AI response.")


def process_chain(chain, question: str, context_document: Document) -> str:
    """Processes the chain with the given question and context."""
    ai_response = chain.invoke({"input": question, "chat_history": [], "context": [context_document]})
    return ai_response.content if hasattr(ai_response, "content") else str(ai_response)


async def process_uploaded_file(file: UploadFile) -> str:
    """Reads and extracts text from an uploaded file."""
    file_data = await file.read()
    file_extension = file.filename.split(".")[-1].lower()

    if file_extension in ["jpg", "jpeg", "png"]:
        return extract_text_from_image(file_data)
    elif file_extension == "pdf":
        return extract_text_from_pdf(file_data)
    else:
        raise HTTPException(status_code=400, detail="Unsupported file type. Please upload an image or PDF.")


@app.post("/extract-transactions")
async def extract_transactions(file: UploadFile = File(...)):
    try:
        extracted_text = await process_uploaded_file(file)
        context_document = create_context_document(extracted_text)

        question = """Extract all transactions from this bank statement and structure them in JSON format with:
        - account_title
        - account_number
        - statement_duration
        - average_balance
        - transactions:
        - date (DD/MM/YYYY)
        - particulars
        - debit
        - credit
        - balance
        Ignore non-transactional text and maintain transaction sequence."""

        response = process_chain(question_answer_chain, question, context_document)
        transactions = extract_json_from_response(response)

        return JSONResponse(content={"transactions": transactions})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/extract-salary")
async def extract_salary(file: UploadFile = File(...)):
    try:
        extracted_text = await process_uploaded_file(file)
        context_document = create_context_document(extracted_text)

        question = """Extract the following details from this salary slip in JSON format:
        - name
        - company_Name
        - designation
        - employee_since
        - gross_salary
        Ignore irrelevant text."""

        response = process_chain(salary_answer_chain, question, context_document)
        salary_data = extract_json_from_response(response)

        return JSONResponse(content=salary_data)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/extract-aof")
async def extract_aof(file: UploadFile = File(...)):
    try:
        extracted_text = await process_uploaded_file(file)
        context_document = create_context_document(extracted_text)

        question = """Parse the provided bank account-opening form (AOF) image and extract the data into a structured JSON object. The form contains typed (computer-printed) field names and user-provided responses, which may be handwritten text or indicated by a ticked checkbox. Follow these guidelines:

Key-Value Pairs: Each key in the JSON object should be the exact typed field name from the form, and the corresponding value should be the user-provided response.
Handwritten Text: Extract the content accurately. Replace any unclear or illegible characters with '?'.
Checkboxes: For ticked checkboxes, identify all selected options and return the nearby printed label as the value. If multiple checkboxes are ticked for the same field, return all selected values as a list.
Preserve Original Wording: Do not infer or assume missing data. Maintain the exact wording and structure of the form.
Output Format: Return only the JSON object without any additional explanations, metadata, or formatting.
Input: The form image or relevant data to be processed.
Output: A structured JSON object representing the extracted data."""

        response = process_chain(aof_answer_chain, question, context_document)
        aof_data = extract_json_from_response(response)

        return JSONResponse(content=aof_data)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
