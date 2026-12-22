"""routes/reports.py - downloadable PDF / CSV / Excel reports built from real database rows."""
import csv
import io
from datetime import datetime, timezone

from flask import Blueprint, current_app, render_template, request, send_file
from flask_login import current_user, login_required
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from database.models import Prediction
from routes.helpers import api_error
from services import metrics_service as ms

reports_bp = Blueprint("reports", __name__)

PRED_HEADERS = ["ID", "Image reference", "Predicted emotion", "Algorithm", "Confidence (%)",
                "Processing time (ms)", "Face detected", "Date/time (UTC)"]
METRIC_HEADERS = ["Algorithm", "Accuracy (%)", "Precision (%)", "Recall (%)", "F1-score (%)",
                  "Training time (s)", "Testing time (s)"]


def _query():
    q = Prediction.query
    if not (current_user.is_admin and request.args.get("scope") == "all"):
        q = q.filter_by(user_id=current_user.id)
    if request.args.get("algorithm"):
        q = q.filter_by(algorithm_name=request.args["algorithm"])
    if request.args.get("emotion"):
        q = q.filter_by(predicted_emotion=request.args["emotion"].lower())
    return q.order_by(Prediction.created_at.desc(), Prediction.id.desc()).all()


def _pred_rows(preds):
    return [[p.id, p.original_filename or p.image_path.split("/")[-1], p.predicted_emotion.title(),
             p.algorithm_name, round(p.confidence, 2), round(p.processing_time * 1000, 2),
             "Yes" if p.face_detected else "No (full image)", p.created_at.strftime("%Y-%m-%d %H:%M:%S")]
            for p in preds]


def _metric_rows():
    pct = lambda v: round(v * 100, 2) if v is not None else "n/a"
    num = lambda v: round(v, 2) if v is not None else "n/a"
    return [[m["algorithm"], pct(m["accuracy"]), pct(m["precision"]), pct(m["recall"]), pct(m["f1_score"]),
             num(m["training_time"]), num(m["testing_time"])] for m in ms.load_metrics(current_app.config)]


def _stamp():
    return datetime.now(timezone.utc).replace(tzinfo=None).strftime("%Y%m%d_%H%M%S")


@reports_bp.route("/reports")
@login_required
def reports_page():
    return render_template("reports.html")


@reports_bp.get("/api/reports/csv")
@login_required
def report_csv():
    preds = _query()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([current_app.config["PROJECT_TITLE"]])
    w.writerow(["User", current_user.name, current_user.email])
    w.writerow(["Generated (UTC)", datetime.now(timezone.utc).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")])
    w.writerow([])
    w.writerow(PRED_HEADERS)
    w.writerows(_pred_rows(preds))
    metrics = _metric_rows()
    w.writerow([])
    w.writerow(["Model performance comparison (test set)"])
    if metrics:
        w.writerow(METRIC_HEADERS)
        w.writerows(metrics)
    else:
        w.writerow(["No evaluation results available."])
    data = io.BytesIO(("﻿" + buf.getvalue()).encode("utf-8"))
    return send_file(data, mimetype="text/csv", as_attachment=True, download_name=f"fer_report_{_stamp()}.csv")


@reports_bp.get("/api/reports/excel")
@login_required
def report_excel():
    preds = _query()
    wb = Workbook()
    head_font, head_fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1E3A8A")

    def sheet(ws, headers, rows, start=1):
        for c, h in enumerate(headers, 1):
            cell = ws.cell(row=start, column=c, value=h)
            cell.font, cell.fill = head_font, head_fill
            cell.alignment = Alignment(horizontal="center")
        for r, row in enumerate(rows, start + 1):
            for c, v in enumerate(row, 1):
                ws.cell(row=r, column=c, value=v)
        for c in range(1, len(headers) + 1):
            width = max([len(str(headers[c - 1]))] + [len(str(r[c - 1])) for r in rows]) + 3
            ws.column_dimensions[get_column_letter(c)].width = min(width, 45)

    ws = wb.active
    ws.title = "Summary"
    for i, (k, v) in enumerate([
        ("Project", current_app.config["PROJECT_TITLE"]), ("User", current_user.name),
        ("Email", current_user.email), ("Generated (UTC)", datetime.now(timezone.utc).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")),
        ("Predictions in report", len(preds))], 1):
        ws.cell(row=i, column=1, value=k).font = Font(bold=True)
        ws.cell(row=i, column=2, value=v)
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 22, 90
    sheet(wb.create_sheet("Predictions"), PRED_HEADERS, _pred_rows(preds))
    metrics = _metric_rows()
    mws = wb.create_sheet("Model Performance")
    if metrics:
        sheet(mws, METRIC_HEADERS, metrics)
    else:
        mws["A1"] = "No evaluation results available."
    out = io.BytesIO()
    wb.save(out)
    out.seek(0)
    return send_file(out, as_attachment=True, download_name=f"fer_report_{_stamp()}.xlsx",
                     mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


@reports_bp.get("/api/reports/pdf")
@login_required
def report_pdf():
    preds = _query()
    out = io.BytesIO()
    doc = SimpleDocTemplate(out, pagesize=landscape(A4), leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                            title="Facial Expression Recognition Report")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=15, textColor=colors.HexColor("#1E3A8A"))
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor("#4C1D95"))

    def table(headers, rows, widths=None):
        t = Table([headers] + rows, repeatRows=1, colWidths=widths)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        return t

    story = [Paragraph(current_app.config["PROJECT_TITLE"], h1),
             Paragraph(f"<b>User:</b> {current_user.name} ({current_user.email}) &nbsp;&nbsp; "
                       f"<b>Generated (UTC):</b> {datetime.now(timezone.utc).replace(tzinfo=None):%Y-%m-%d %H:%M} &nbsp;&nbsp; "
                       f"<b>Predictions:</b> {len(preds)}", ss["Normal"]),
             Spacer(1, 10), Paragraph("Prediction results", h2)]
    limit = 300
    if preds:
        rows = [[str(c)[:38] for c in r] for r in _pred_rows(preds[:limit])]
        story.append(table(PRED_HEADERS, rows, [1.2 * cm, 6 * cm, 3 * cm, 2.8 * cm, 2.6 * cm, 3.2 * cm, 3.2 * cm, 4 * cm]))
        if len(preds) > limit:
            story.append(Paragraph(f"Showing the {limit} most recent of {len(preds)} predictions. "
                                   "Use the CSV or Excel report for the full list.", ss["Italic"]))
    else:
        story.append(Paragraph("No predictions match the selected filters.", ss["Normal"]))
    story += [Spacer(1, 14), Paragraph("Model performance comparison (test set)", h2)]
    metrics = _metric_rows()
    story.append(table(METRIC_HEADERS, metrics) if metrics else
                 Paragraph("No evaluation results available. Run train_models.py and place the results in results/metrics.",
                           ss["Normal"]))
    doc.build(story)
    out.seek(0)
    return send_file(out, mimetype="application/pdf", as_attachment=True, download_name=f"fer_report_{_stamp()}.pdf")
