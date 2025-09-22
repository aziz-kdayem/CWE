import os
import re
import json
import zipfile
import tempfile
from flask import Flask, request, render_template, jsonify, send_file
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import boto3

# ================== CONFIG ==================
MODEL_DIR = "deberta_csharp_muultilabel"
RESULTS_FOLDER = os.path.join(os.getcwd(), "static", "results")
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# ================== PIPELINE FUNCTIONS ==================

def load_bert_model(model_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    with open(os.path.join(model_dir, "classes.txt")) as f:
        classes = [line.strip() for line in f.readlines()]
    return model, tokenizer, classes, device

def predict_cwe(model, tokenizer, classes, device, csharp_code, threshold=0.02):
    inputs = tokenizer(csharp_code, truncation=True, padding="max_length",
                       max_length=512, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.sigmoid(logits).cpu().numpy()[0]  # multi-label
    selected = [classes[i] for i, p in enumerate(probs) if p >= threshold]
    return selected

def predict_json(file_path, model_dir,
                 LLM_id="eu.anthropic.claude-3-7-sonnet-20250219-v1:0",
                 max_tokens=900, top_p=0.5, temperature=0.3):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        code_content = f.read().strip()

    model, tokenizer, classes, device = load_bert_model(model_dir)
    cwe_ids = predict_cwe(model, tokenizer, classes, device, code_content)

    # Prompt for multi-label analysis
    prompt = f"""
You are a CWE vulnerability detection assistant.

The model predicts this code may contain the following CWE IDs: {", ".join(cwe_ids)}.

For EACH CWE ID:
- Identify the exact vulnerable line(s) of code (with line numbers).  
- Provide the CWE ID.  
- Provide the vulnerable line content.  
- Give a one-sentence explanation of why this CWE applies.  

Respond strictly in JSON format as a list:
[
  {{
    "cwe": "CWE-XXX",
    "line": <line_number>,
    "content": "<line_content>",
    "description": "<short vulnerability explanation>"
  }},
  ...
]

Code:
{code_content}
"""

    bedrock = boto3.client(service_name="bedrock-runtime", region_name="eu-central-1")
    payload = {
        "anthropic_version": "bedrock-2023-05-31",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    response = bedrock.invoke_model(
        modelId=LLM_id,
        body=json.dumps(payload),
        contentType="application/json",
        accept="application/json"
    )
    response_body = json.loads(response["body"].read())
    model_output = response_body["content"][0]["text"].strip()
    cleaned_output = re.sub(r"^```(?:json)?|```$", "", model_output, flags=re.MULTILINE).strip()

    try:
        vuln_info = json.loads(cleaned_output)
        # Reorder keys consistently
        vuln_info = [
            {
                "cwe": v.get("cwe"),
                "line": v.get("line"),
                "content": v.get("content"),
                "description": v.get("description")
            } for v in vuln_info
        ]
    except Exception:
        vuln_info = [{"cwe": None, "line": None, "content": None, "description": cleaned_output}]

    return {
        "file": os.path.basename(file_path),
        "findings": vuln_info
    }

def predict_folder(folder_path, model_dir,
                   LLM_id="eu.anthropic.claude-3-7-sonnet-20250219-v1:0",
                   max_tokens=700, top_p=0.5, temperature=0.3):
    results = []
    for root, _, files in os.walk(folder_path):
        for fname in files:
            if fname.endswith(".cs"):
                file_path = os.path.join(root, fname)
                try:
                    result = predict_json(file_path, model_dir, LLM_id, max_tokens, top_p, temperature)
                    results.append(result)
                except Exception as e:
                    results.append({
                        "file": fname,
                        "findings": [{
                            "cwe": None,
                            "line": None,
                            "content": None,
                            "description": f"Error: {str(e)}"
                        }]
                    })
    return results

# ================== FLASK APP ==================

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        uploaded_file = request.files.get("file")

        if not uploaded_file or uploaded_file.filename == "":
            return "No file uploaded", 400

        filename = uploaded_file.filename
        temp_dir = tempfile.mkdtemp()

        # ---- Single .cs file ----
        if filename.endswith(".cs"):
            file_path = os.path.join(temp_dir, filename)
            uploaded_file.save(file_path)
            result = predict_json(file_path, MODEL_DIR)

            # Save JSON automatically
            json_name = os.path.splitext(filename)[0] + ".json"
            json_path = os.path.join(RESULTS_FOLDER, json_name)
            with open(json_path, "w") as f:
                json.dump(result, f, indent=2)

            download_link = f"/download/{os.path.basename(json_path)}"
            return jsonify({"results": result, "download": download_link})

        # ---- Zip folder ----
        elif filename.endswith(".zip"):
            zip_path = os.path.join(temp_dir, filename)
            uploaded_file.save(zip_path)

            extract_folder = os.path.join(temp_dir, "unzipped")
            os.makedirs(extract_folder, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(extract_folder)

            results = predict_folder(extract_folder, MODEL_DIR)

            json_name = os.path.splitext(filename)[0] + ".json"
            json_path = os.path.join(RESULTS_FOLDER, json_name)
            with open(json_path, "w") as f:
                json.dump(results, f, indent=2)

            download_link = f"/download/{os.path.basename(json_path)}"
            return jsonify({"results": results, "download": download_link})

        else:
            return "Unsupported file type. Upload a .cs or .zip", 400
    return render_template("index.html")

@app.route("/download/<filename>")
def download(filename):
    file_path = os.path.join(RESULTS_FOLDER, filename)
    if not os.path.exists(file_path):
        return "File not found", 404
    return send_file(file_path, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
