from pathlib import Path
import os
import joblib
import gradio as gr

ROOT = Path(__file__).resolve().parent
model = joblib.load(ROOT / "phishing_model.pkl")
vectorizer = joblib.load(ROOT / "tfidf_vectorizer.pkl")

def detect_message(message):
    if not message or not message.strip():
        return "Please enter a message.", "No message was provided."

    x = vectorizer.transform([message.strip()])
    label = model.predict(x)[0].lower()
    probabilities = model.predict_proba(x)[0]
    score = float(max(probabilities) * 100)

    class_scores = "\n".join(
        f"{str(cls).upper()}: {prob * 100:.2f}%"
        for cls, prob in zip(model.classes_, probabilities)
    )

    descriptions = {
        "ham": "No spam-like pattern detected by the model.",
        "spam": "Potential spam message detected.",
        "smishing": "Potential phishing SMS detected."
    }

    note = (
        f"{descriptions.get(label, 'Prediction generated.')}\n"
        f"Model score: {score:.1f}%\n"
        f"Class probabilities:\n{class_scores}\n\n"
        "This is an educational prototype. A HAM result does not guarantee "
        "safety. Do not open unexpected links or share OTPs, passwords, "
        "or banking details."
    )

    return label.upper(), note

demo = gr.Interface(
    fn=detect_message,
    inputs=gr.Textbox(lines=5, label="Enter an SMS message",
                      placeholder="Paste your message here…"),
    outputs=[gr.Textbox(label="Prediction"),
             gr.Textbox(label="Detection result", lines=5)],
    title="AI Phishing Message Detection for Mobile Users",
    description="Classifies SMS text as Ham, Spam, or Smishing using TF-IDF and Logistic Regression.",
    examples=[
        ["Hey, are you coming to college tomorrow?"],
        ["Congratulations! You have won a free prize. Click this link now!"],
        ["Your account is suspended. Verify your details immediately."]
    ],
    theme=gr.themes.Soft()
)

if __name__ == "__main__":
    demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000))
    )
