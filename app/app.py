import io
import os
from datetime import datetime
from xml.sax.saxutils import escape

from flask import Flask, jsonify, render_template, request, send_file
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

app = Flask(__name__)
app.json.sort_keys = False

QUESTIONS = [
    "Little interest or pleasure in doing things",
    "Feeling down, depressed, or hopeless",
    "Trouble falling or staying asleep, or sleeping too much",
    "Feeling tired or having little energy",
    "Poor appetite or overeating",
    "Feeling bad about yourself—or that you are a failure or have let yourself or your family down",
    "Trouble concentrating on things, such as reading the newspaper or watching television",
    "Moving or speaking so slowly that other people could have noticed? Or the opposite—being so fidgety or restless that you have been moving around a lot more than usual",
    "Thoughts that you would be better off dead or of hurting yourself in some way",
]

ANSWERS = ["Not at all", "Several days", "More than half the days", "Nearly every day"]

SYMPTOMS = [
    "Loss of interest or enjoyment",
    "Low mood or hopelessness",
    "Sleep problems",
    "Tiredness or low energy",
    "Changes in appetite",
    "Feeling bad about yourself",
    "Trouble concentrating",
    "Slowed movement or restlessness",
    "Thoughts of being better off dead or of self-harm",
]

SELF_HARM_QUESTION = 8
MAX_TOTAL = 3 * len(QUESTIONS)
QUICK_QUESTIONS = [0, 1, SELF_HARM_QUESTION]

QUICK_STOP_MESSAGE = (
    "You answered \"Not at all\" to all three questions, so your full PHQ-9 score is very likely under 10, "
    "the range for minimal or mild symptoms. You can stop here, or answer the other 6 questions for an exact score."
)
QUICK_CONTINUE_MESSAGE = "Please answer the other 6 questions for your result."

BANDS = [
    (4, "Minimal", "Your answers suggest minimal or no symptoms of depression over the last 2 weeks."),
    (9, "Mild", "Your answers suggest mild symptoms of depression over the last 2 weeks."),
    (14, "Moderate", "Your answers suggest moderate symptoms of depression over the last 2 weeks."),
    (19, "Moderately severe", "Your answers suggest moderately severe symptoms of depression over the last 2 weeks."),
    (27, "Severe", "Your answers suggest severe symptoms of depression over the last 2 weeks."),
]

PROFESSIONAL_HELP = {
    "Moderate": "A score of 10 or more is a good reason to talk to a doctor or counsellor about how you've been feeling.",
    "Moderately severe": "Please talk to a doctor or counsellor soon about how you've been feeling.",
    "Severe": "Please talk to a doctor or mental health professional as soon as you can.",
}

SYMPTOM_TIPS = [
    "Making time for small things you used to enjoy may help.",
    "Talking with someone you trust about how you feel may help.",
    "Reducing screen time before bed may improve your sleep.",
    "Prioritizing rest and a consistent sleep routine may help.",
    "Regular, balanced meals can support your wellbeing.",
    "Practicing self-compassion may help.",
    "Short, focused work sessions with breaks may help.",
    "Light physical activity, like a short walk, may help.",
    None,
]

SAFETY_TEXT = (
    "<b>Please reach out today.</b> You said you've had thoughts that you would be better off dead "
    "or of hurting yourself. You don't have to handle this alone. In India, call Tele-MANAS on 14416 "
    "or 1-800-891-4416: it's free, open 24/7 and available in many languages. If you might act on "
    "these thoughts or are in danger now, call 112. Outside India, find a helpline at findahelpline.com."
)

DISCLAIMER = (
    "This report is for awareness and education only. It is not a diagnosis and does not replace a "
    "doctor or mental health professional. The PHQ-9 was developed by Drs. Robert L. Spitzer, "
    "Janet B. W. Williams, Kurt Kroenke and colleagues, with an educational grant from Pfizer Inc."
)


def parse_answers(payload, count=len(QUESTIONS)):
    if not isinstance(payload, dict):
        return None, "Send a JSON object with an 'answers' list."
    answers = payload.get("answers")
    if not isinstance(answers, list) or len(answers) != count:
        return None, f"'answers' must be a list of {count} numbers, one for each question."
    for number, answer in enumerate(answers, start=1):
        if isinstance(answer, bool) or not isinstance(answer, int) or not 0 <= answer <= 3:
            return None, f"Answer {number} must be a whole number from 0 to 3."
    return answers, None


def severity_for(total):
    for upper, name, summary in BANDS:
        if total <= upper:
            return name, summary
    raise ValueError(f"total out of range: {total}")


def assess(answers):
    total = sum(answers)
    severity, summary = severity_for(total)
    ranked = sorted((i for i, a in enumerate(answers) if a > 0), key=lambda i: (-answers[i], i))
    symptoms = [f"{SYMPTOMS[i]}: {ANSWERS[answers[i]].lower()}" for i in ranked[:5]]
    suggestions = []
    if severity in PROFESSIONAL_HELP:
        suggestions.append(PROFESSIONAL_HELP[severity])
    suggestions += [SYMPTOM_TIPS[i] for i in ranked if SYMPTOM_TIPS[i]]
    if not suggestions:
        suggestions.append("Keep up the routines that help you feel well.")
    return {
        "total": total,
        "max_total": MAX_TOTAL,
        "severity": severity,
        "summary": summary,
        "symptoms": symptoms,
        "suggestions": suggestions[:3],
        "safety_concern": answers[SELF_HARM_QUESTION] > 0,
    }


def quick_check(answers):
    can_stop = all(answer == 0 for answer in answers)
    return {
        "can_stop": can_stop,
        "message": QUICK_STOP_MESSAGE if can_stop else QUICK_CONTINUE_MESSAGE,
        "safety_concern": answers[-1] > 0,
    }


def build_report(answers, result):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="PHQ-9 self-check report",
    )
    styles = getSampleStyleSheet()
    body = styles["BodyText"]
    small = ParagraphStyle("Small", parent=body, fontSize=8.5, leading=11, textColor=colors.HexColor("#475467"))

    story = [
        Paragraph("PHQ-9 self-check report", styles["Title"]),
        Paragraph(datetime.now().strftime("%d %B %Y"), body),
        Spacer(1, 4 * mm),
    ]
    if result["safety_concern"]:
        box = Table([[Paragraph(SAFETY_TEXT, body)]], colWidths=[doc.width])
        box.setStyle(TableStyle([
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#b42318")),
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef3f2")),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        story += [box, Spacer(1, 5 * mm)]

    story += [
        Paragraph(f"Score: {result['total']} out of {MAX_TOTAL} ({escape(result['severity'])})", styles["Heading2"]),
        Paragraph(escape(result["summary"]), body),
    ]
    if result["symptoms"]:
        story.append(Paragraph("What added the most to your score", styles["Heading3"]))
        story += [Paragraph(f"• {escape(s)}", body) for s in result["symptoms"]]
    story.append(Paragraph("Things that may help", styles["Heading3"]))
    story += [Paragraph(f"• {escape(s)}", body) for s in result["suggestions"]]

    story.append(Paragraph("Your answers (over the last 2 weeks)", styles["Heading3"]))
    rows = [
        [Paragraph(f"{number}. {escape(question)}", body), Paragraph(ANSWERS[answer], body)]
        for number, (question, answer) in enumerate(zip(QUESTIONS, answers), start=1)
    ]
    table = Table(rows, colWidths=[doc.width * 0.68, doc.width * 0.32])
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#d0d5dd")),
    ]))
    story += [table, Spacer(1, 6 * mm), Paragraph(escape(DISCLAIMER), small)]

    doc.build(story)
    buffer.seek(0)
    return buffer


@app.route("/")
def home():
    return render_template("index.html", questions=QUESTIONS, answers=ANSWERS, quick_questions=QUICK_QUESTIONS)


@app.route("/assess", methods=["POST"])
def assess_route():
    answers, error = parse_answers(request.get_json(silent=True))
    if error:
        return jsonify({"error": error}), 400
    return jsonify(assess(answers))


@app.route("/quick-check", methods=["POST"])
def quick_check_route():
    answers, error = parse_answers(request.get_json(silent=True), count=len(QUICK_QUESTIONS))
    if error:
        return jsonify({"error": error}), 400
    return jsonify(quick_check(answers))


@app.route("/report", methods=["POST"])
def report_route():
    answers, error = parse_answers(request.get_json(silent=True))
    if error:
        return jsonify({"error": error}), 400
    pdf = build_report(answers, assess(answers))
    return send_file(pdf, as_attachment=True, download_name="PHQ9_Self_Check.pdf", mimetype="application/pdf")


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
