# --- 1. Import Libraries ---
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import pipeline, set_seed
import torch
import logging

# --- 2. Initialize the App and AI Model ---

# Set a basic configuration for the logger
logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
CORS(app) # Allow your chatbot.html to make requests

# Define the model to use (the fast 'micro' model)
model_name = "ibm-granite/granite-4.0-h-micro"
pipe = None # We'll load the model in a moment

try:
    logging.info(f"Loading Hugging Face model: {model_name}...")
    
    # Check if a GPU is available and use it
    device = 0 if torch.cuda.is_available() else -1 # 0 for first GPU, -1 for CPU
    
    # --- STABLE VERSION ---
    # Load the model without advanced optimizations first
    pipe = pipeline(
        "text-generation", 
        model=model_name,
        device=device
        # We are intentionally leaving out torch_dtype and load_in_8bit
        # to ensure maximum compatibility and prevent crashes.
    )
    
    logging.info("Model loaded successfully!")
    
except Exception as e:
    logging.error(f"Error loading model: {e}")
    # If this fails, it's likely a missing library or hardware issue.
    pipe = None

# --- 3. Define the API Route ---
@app.route('/ask', methods=['POST'])
def ask_bot():
    global pipe
    
    if pipe is None:
        logging.error("Pipeline is not initialized. The server may have failed to load the model.")
        return jsonify({"error": "AI model is not ready. Please check the server logs."}), 500

    # 1. Get the prompt from the HTML
    data = request.json
    if not data or 'prompt' not in data:
        return jsonify({"error": "Invalid request. 'prompt' is required."}), 400
        
    user_prompt = data['prompt']
    logging.info(f"Received prompt: '{user_prompt}'")

    # --- FINANCIAL CONTEXT (COMMENTED OUT as requested) ---
    #
    # if 'context' not in data:
    #     return jsonify({"error": "Invalid request. 'context' is required."}), 400
    #     
    # context = data['context']
    #
    # # 2. Extract financial data from the context
    # savings = context.get('savings', 0)
    # tax_rate = context.get('tax_rate', 0)
    # transactions = context.get('transactions', []) # Expenses
    # income_transactions = context.get('income_transactions', []) # Income
    # 
    # # 3. Create a financial summary in Python
    # total_expenses = 0
    # expense_categories = {}
    # for trans in transactions:
    #     amount = trans.get('amount', 0)
    #     category = trans.get('category', 'Other')
    #     total_expenses += amount
    #     if category not in expense_categories:
    #         expense_categories[category] = 0
    #     expense_categories[category] += amount
    #     
    # total_income = 0
    # for trans in income_transactions:
    #     amount = trans.get('amount', 0)
    #     total_income += amount
    #
    # total_taxes = total_income * (tax_rate / 100)
    # net_cashflow = total_income - total_expenses - total_taxes
    #
    # # 4. Build a special prompt for the AI
    # financial_summary = f"""
# Here is the user's current financial data:
# - Total Savings: ₹{savings:,.2f}
# - Tax Rate: {tax_rate}%
# - Total Income: ₹{total_income:,.2f}
# - Total Expenses: ₹{total_expenses:,.2f}
# - Total Taxes Paid: ₹{total_taxes:,.2f}
# - Net Cashflow: ₹{net_cashflow:,.2f}
# - Expense Breakdown by Category: {expense_categories}
# """
    #
    # formatted_prompt = f"""
# {financial_summary}
# Based *only* on the financial data provided above, answer the following question. Be helpful and concise.
# Question: {user_prompt}
# Answer:"""
    #
    # --- END OF COMMENTED OUT SECTION ---

    # We will use a simple prompt since context is commented out
    formatted_prompt = f"Question: {user_prompt}\nAnswer:"
    
    try:
        # 5. Generate the response using the model
        logging.info("Asking AI model for a response...")
        response = pipe(
            formatted_prompt, 
            max_new_tokens=150, # Max length of the *answer*
            num_return_sequences=1,
            eos_token_id=pipe.tokenizer.eos_token_id
        )
        logging.info("AI model generated a response.")
        
        bot_response = response[0]["generated_text"]
        
        # 6. Clean the response to get only the answer
        answer_only = bot_response.split(formatted_prompt)[-1].strip()

        if not answer_only:
            answer_only = "I'm not sure how to respond to that."
            
        logging.info(f"Generated answer: '{answer_only}'")
        
        # 7. Send the clean answer back to the HTML
        return jsonify({"answer": answer_only})

    except Exception as e:
        logging.error(f"Error during model inference: {e}")
        return jsonify({"error": f"Error generating response: {e}"}), 500

# --- 4. Run the Server ---
if __name__ == '__main__':
    # Makes the server run when you execute 'python server.py'
    logging.info("Starting FinBot backend server on http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=False)
