from pathlib import Path
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

DATA_DIR.mkdir(exist_ok=True)

PDF_PATH = DATA_DIR / "fleet_operations.pdf"

styles = getSampleStyleSheet()

document = SimpleDocTemplate(
    str(PDF_PATH),
    pagesize=A4
)

story = []

sections = [
    (
        "01 | Fleet Availability and Downtime",
        [
            "Fleet availability measures the percentage of "
            "fleet vehicles available for operations at a "
            "specified time.",

            "Fleet Availability (%) = "
            "(Available Vehicles / Total Fleet Vehicles) x 100.",

            "Vehicle downtime represents the duration for "
            "which a vehicle is unavailable for operations.",

            "Training example: A fictional fleet contains "
            "20 vehicles, of which 16 are available. "
            "Fleet availability is 80 percent."
        ]
    ),
    (
        "02 | Fleet Performance Indicators",
        [
            "Fleet fuel efficiency is calculated by dividing "
            "total distance travelled by total fuel consumed.",

            "Fleet utilization measures actual operating "
            "hours relative to available operating hours.",

            "Fleet Utilization (%) = "
            "(Actual Operating Hours / Available Operating Hours) x 100.",

            "Maintenance compliance measures the percentage "
            "of scheduled maintenance activities due in a "
            "period that are completed on time."
        ]
    ),
    (
        "03 | Maintenance Escalation",
        [
            "Maintenance issues should be recorded with the "
            "vehicle ID, reported symptom, date and status.",

            "Unresolved issues should be assigned to an "
            "appropriate qualified maintenance team.",

            "Safety-related concerns require qualified "
            "assessment before operational clearance.",

            "Training case OPS-401: Fictional truck T-202 "
            "has a reported brake pressure warning. "
            "The assigned team is Brake Systems Diagnostics. "
            "The case status is pending inspection."
        ]
    )
]

for index, (heading, paragraphs) in enumerate(sections):

    story.append(
        Paragraph("FLEET AI LAB", styles["Title"])
    )

    story.append(
        Paragraph(
            "Synthetic Fleet Operations Reference",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(heading, styles["Heading1"])
    )

    story.append(Spacer(1, 12))

    for paragraph in paragraphs:

        story.append(
            Paragraph(paragraph, styles["BodyText"])
        )

        story.append(Spacer(1, 12))

    story.append(
        Paragraph(
            "Fictional training material for AI testing only. "
            "Not an official manufacturer document.",
            styles["Italic"]
        )
    )

    if index < len(sections) - 1:
        story.append(PageBreak())

document.build(story)

print("PDF created successfully.")
print("Location:", PDF_PATH)