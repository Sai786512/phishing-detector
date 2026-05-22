# 🛡️ PhishGuard — Phishing Email Detection Tool

## What it does
A machine learning web tool that classifies emails as **Phishing** or **Safe** using a
Random Forest classifier trained on 300 email samples (150 phishing + 150 legitimate).

**Model Features:**
- TF-IDF vectorization (n-grams 1–2, 3000 features)
- Manual feature extraction: URL count, urgency words, threat language, money keywords, suspicious TLDs, CAPS count, etc.
- 5-fold cross-validation reported
- Confusion matrix displayed live in the UI

---

## ✅ Requirements

| Requirement | Version |
|---|---|
| Python | 3.9 or higher |
| pip | Latest |
| VS Code | Any recent version |

---

## 🚀 Step-by-Step Setup in VS Code

### Step 1 — Open the folder
1. Open **VS Code**
2. Go to **File → Open Folder**
3. Select the `phishing_detector` folder

### Step 2 — Open the integrated terminal
Press **Ctrl + `** (backtick) to open the VS Code terminal

### Step 3 — Create a virtual environment (recommended)
```bash
python -m venv venv
```

Activate it:
- **Windows:**
  ```bash
  venv\Scripts\activate
  ```
- **Mac/Linux:**
  ```bash
  source venv/bin/activate
  ```

You should see `(venv)` in your terminal prompt.

### Step 4 — Install dependencies
```bash
pip install -r requirements.txt
```

This installs Flask, scikit-learn, and numpy.

### Step 5 — Run the app
```bash
python app.py
```

You will see output like:
```
🔧 Training phishing detection model...
✅ Model trained! Accuracy: 97.XX%

🚀 Phishing Detection Tool running at: http://localhost:5000
```

### Step 6 — Open in your browser
Visit: **http://localhost:5000**

---

## 🧪 How to Use the Tool

1. **Paste** any email text into the analyzer box
2. Click **▶ ANALYZE EMAIL** (or press Ctrl+Enter)
3. See the result: **Phishing 🚨** or **Safe ✅**
4. View:
   - Confidence percentage
   - Phishing vs Safe probability bars
   - Threat indicator flags (what triggered the detection)
5. Use **"Load Phishing"** or **"Load Safe"** buttons to test with example emails

---

## 📊 Model Details

| Property | Value |
|---|---|
| Algorithm | Random Forest (150 trees) |
| Vectorizer | TF-IDF, bigrams, 3000 features |
| Dataset | 300 emails (150 phishing + 150 safe) |
| Train/Test split | 80% / 20% |
| Validation | 5-fold cross-validation |

---

## 📁 Project Structure

```
phishing_detector/
├── app.py              ← Main Flask app + ML model
├── requirements.txt    ← Python dependencies
├── README.md           ← This file
└── templates/
    └── index.html      ← Web UI
```

---

## 🛑 Stopping the Server

Press **Ctrl + C** in the terminal to stop the Flask server.

---

## 💡 Tips

- The model retrains every time you start the app (takes ~2 seconds)
- You can add more training emails directly in `app.py` under `PHISHING_EMAILS` or `SAFE_EMAILS`
- Port 5000 is the default; change `port=5000` in `app.py` if needed
