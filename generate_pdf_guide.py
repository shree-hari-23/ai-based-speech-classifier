"""
Script to generate a comprehensive, publication-quality PDF guide for
EmotiSound AI – Acoustic Speech Emotion Recognition System.
Written in simple English with complete library explanations and Q&A.
"""

import os
import sys
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    KeepTogether,
    HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    """
    Two-pass canvas to dynamically compute and print total page count
    along with running header and footer on every page.
    """
    def __init__(self, *args, **kwargs):
        super(NumberedCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_header_footer(num_pages)
            super(NumberedCanvas, self).showPage()
        super(NumberedCanvas, self).save()

    def draw_header_footer(self, total_pages):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))

        # Running Header (pages 2+)
        if self._pageNumber > 1:
            self.drawString(36, 11 * inch - 30, "EmotiSound AI – Speech Emotion Recognition | End-to-End System Guide")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(36, 11 * inch - 34, 8.5 * inch - 36, 11 * inch - 34)

        # Running Footer (all pages)
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(36, 40, 8.5 * inch - 36, 40)

        page_str = f"Page {self._pageNumber} of {total_pages}"
        self.drawRightString(8.5 * inch - 36, 28, page_str)
        self.drawString(36, 28, "Confidential & Educational Project Reference | Acoustic SER")
        self.restoreState()


def create_pdf(output_path: str):
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=42,
        bottomMargin=46
    )

    styles = getSampleStyleSheet()

    # Custom Palette
    primary_color = colors.HexColor("#1E293B")    # Slate 800
    accent_indigo = colors.HexColor("#4F46E5")    # Indigo 600
    accent_teal = colors.HexColor("#0D9488")      # Teal 600
    text_dark = colors.HexColor("#0F172A")        # Slate 900
    text_muted = colors.HexColor("#475569")       # Slate 600
    bg_light = colors.HexColor("#F8FAFC")         # Slate 50
    bg_card = colors.HexColor("#EEF2F6")          # Soft gray-blue
    border_color = colors.HexColor("#CBD5E1")     # Slate 300

    # Custom Typography Styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=26,
        textColor=colors.HexColor("#FFFFFF"),
        alignment=1  # Centered
    )

    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#E2E8F0"),
        alignment=1
    )

    h1_style = ParagraphStyle(
        "Heading1_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=19,
        textColor=accent_indigo,
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        "Heading2_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=primary_color,
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        "Body_Custom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=14,
        textColor=text_dark,
        spaceAfter=5
    )

    bullet_style = ParagraphStyle(
        "Bullet_Custom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13.5,
        textColor=text_dark,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=3
    )

    q_style = ParagraphStyle(
        "Question_Style",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=14,
        textColor=accent_indigo,
        spaceBefore=8,
        spaceAfter=2,
        keepWithNext=True
    )

    a_style = ParagraphStyle(
        "Answer_Style",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13.5,
        textColor=text_dark,
        spaceAfter=6
    )

    table_header_style = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11,
        textColor=colors.white,
        alignment=0
    )

    table_cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=text_dark
    )

    table_cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=11,
        textColor=text_dark
    )

    callout_style = ParagraphStyle(
        "Callout",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1E3A8A")
    )

    story = []

    # =========================================================================
    # COVER / HEADER BANNER
    # =========================================================================
    banner_data = [
        [
            Paragraph("🎙️ <b>EMOTISOUND AI: SPEECH EMOTION RECOGNITION</b>", title_style)
        ],
        [
            Paragraph("<b>End-to-End System Architecture, Signal Processing, Machine Learning, Deep Learning, Gemini AI Explainer & Interview Q&A</b><br/><i>Explained in Simple, Plain English for Students, Engineers & Viva Examination</i>", subtitle_style)
        ]
    ]
    banner_table = Table(banner_data, colWidths=[7.75 * inch])
    banner_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), primary_color),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 14),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 14),
        ('LEFTPADDING', (0, 0), (-1, -1), 16),
        ('RIGHTPADDING', (0, 0), (-1, -1), 16),
        ('BOX', (0, 0), (-1, -1), 1.5, accent_indigo),
    ]))
    story.append(banner_table)
    story.append(Spacer(1, 12))

    # =========================================================================
    # SECTION 1: THE BIG PICTURE
    # =========================================================================
    story.append(Paragraph("1. The Big Picture: What is This Project?", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=accent_indigo, spaceBefore=1, spaceAfter=6))

    story.append(Paragraph(
        "When you speak to a friend on the phone, your ears and brain instantly know if they are <b>Happy</b>, <b>Sad</b>, <b>Angry</b>, or <b>Calm</b>—even before you process the meaning of the words! You hear it in their <b>pitch</b> (how high or low their voice sounds), their <b>energy/loudness</b>, their <b>speech speed (cadence)</b>, and their <b>vocal tone (timbre)</b>.",
        body_style
    ))
    story.append(Paragraph(
        "<b>EmotiSound AI</b> teaches a computer to do the exact same thing using Artificial Intelligence. When a user uploads an audio clip or speaks into their microphone, the computer analyzes the physical sound waves, converts them into mathematical frequency maps, and classifies the voice into one of <b>8 canonical human emotions</b>:",
        body_style
    ))

    emotions_data = [
        [Paragraph("<b>Emotion</b>", table_header_style), Paragraph("<b>Acoustic Sign in Human Speech</b>", table_header_style), Paragraph("<b>Real-Life Example</b>", table_header_style)],
        [Paragraph("<b>Happy</b>", table_cell_bold), Paragraph("High pitch, wide pitch swings, energetic volume, bright tone", table_cell_style), Paragraph("Celebrating good exam news with friends", table_cell_style)],
        [Paragraph("<b>Sad</b>", table_cell_bold), Paragraph("Low pitch, slow pace, soft volume, flat and falling intonation", table_cell_style), Paragraph("Speaking quietly after a disappointing result", table_cell_style)],
        [Paragraph("<b>Angry</b>", table_cell_bold), Paragraph("Very loud volume, sharp pitch spikes, harsh tone, fast speech onset", table_cell_style), Paragraph("Shouting in an argument or heavy frustration", table_cell_style)],
        [Paragraph("<b>Neutral</b>", table_cell_bold), Paragraph("Moderate pitch, steady rhythm, normal conversational volume", table_cell_style), Paragraph("Reading a news article or giving driving directions", table_cell_style)],
        [Paragraph("<b>Calm</b>", table_cell_bold), Paragraph("Smooth cadence, lower energy, gentle vocal contours, relaxed tempo", table_cell_style), Paragraph("A meditation guide or bedtime story narrator", table_cell_style)],
        [Paragraph("<b>Fearful</b>", table_cell_bold), Paragraph("Rapid pitch fluctuations, jittery breathing, shaky or strained voice", table_cell_style), Paragraph("Reacting to sudden danger or an earthquake", table_cell_style)],
        [Paragraph("<b>Disgust</b>", table_cell_bold), Paragraph("Slightly delayed cadence, nasal resonance, low harsh pitch drop", table_cell_style), Paragraph("Smelling rotten food or expressing revulsion", table_cell_style)],
        [Paragraph("<b>Surprised</b>", table_cell_bold), Paragraph("Sudden high pitch leap, abrupt volume rise, brief intake of air", table_cell_style), Paragraph("Walking into an unexpected birthday surprise party", table_cell_style)],
    ]
    emotions_table = Table(emotions_data, colWidths=[1.1 * inch, 3.8 * inch, 2.85 * inch])
    emotions_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), accent_indigo),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.5, border_color),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 3.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3.5),
    ]))
    story.append(emotions_table)
    story.append(Spacer(1, 10))

    # =========================================================================
    # SECTION 2: END-TO-END WORKFLOW
    # =========================================================================
    story.append(Paragraph("2. End-to-End Workflow: How an Audio Clip Travels Through the System", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=accent_indigo, spaceBefore=1, spaceAfter=6))

    steps_text = [
        "<b>Step 1 – Audio Ingestion:</b> The user records speech live via browser microphone (`MediaRecorder API`) or uploads an existing WAV/MP3 file on the Next.js web interface.",
        "<b>Step 2 – Signal Conditioning (Librosa):</b> Raw audio is resampled to <b>22,050 Hz</b>, trimmed of silent gaps (below 28 dB), high-pass pre-emphasized to boost high consonants, peak-normalized to 0.95 amplitude, and standardized to exactly <b>3.0 seconds (66,150 samples)</b>.",
        "<b>Step 3 – Acoustic Feature Extraction:</b> The clean sound wave is converted into two forms: (A) a <b>180-number tabular summary</b> (MFCCs, Chroma, Mel bands) for traditional ML, and (B) a <b>sequential matrix of 130 time frames × 180 channels</b> for Deep Learning.",
        "<b>Step 4 – Dual AI/ML Prediction:</b> The audio is processed by our 3 trained models: <b>1D CNN</b> (Deep Learning), <b>MLP</b> (Multi-Layer Perceptron), and <b>SVM</b> (Support Vector Machine), outputting calibrated probability percentages for all 8 emotions.",
        "<b>Step 5 – Gemini AI Acoustic Intelligence:</b> Google Gemini 2.5 Flash analyzes the acoustic metrics (pitch, RMS power, signal-to-noise ratio) and crafts a plain-English explanation plus an exact <b>6-line clinical diagnostic report</b>.",
        "<b>Step 6 – Persistence & Email Delivery:</b> The prediction is stored in the <b>Fluxbase Cloud Database</b>, and the user can click <i>'Send Report'</i> to have the 6-line diagnostic report delivered to their inbox via <b>SMTP SSL (port 465)</b> with an embedded neon logo.",
        "<b>Step 7 – Interactive Dashboard:</b> The user views their interactive waveform, dynamic probability distribution bars, model comparison matrix, and audio quality audit on the Next.js frontend."
    ]
    for step in steps_text:
        story.append(Paragraph(f"• {step}", bullet_style))

    story.append(Spacer(1, 10))

    # =========================================================================
    # SECTION 3: AUDIO SIGNAL PROCESSING
    # =========================================================================
    story.append(Paragraph("3. Audio Signal Processing: Translating Sound Waves into Numbers", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=accent_indigo, spaceBefore=1, spaceAfter=6))

    story.append(Paragraph(
        "Computers cannot understand raw sound waves directly because an audio wave is just a vibrating list of thousands of pressure numbers. We use <b>Digital Signal Processing (DSP)</b> to extract meaningful psychoacoustic features:",
        body_style
    ))

    dsp_data = [
        [Paragraph("<b>Feature</b>", table_header_style), Paragraph("<b>What It Means in Plain English</b>", table_header_style), Paragraph("<b>Emotion Importance</b>", table_header_style)],
        [
            Paragraph("<b>MFCCs (40)</b><br/><i>Mel-Frequency Cepstral Coefficients</i>", table_cell_bold),
            Paragraph("Represents the physical shape of the human vocal tract (throat, tongue, lips). Filters frequencies the way the human inner ear cochlea actually hears them.", table_cell_style),
            Paragraph("Distinguishes distinct vowel resonances and emotional timbre (e.g. tight throat in Anger vs relaxed in Calm).", table_cell_style)
        ],
        [
            Paragraph("<b>Chroma STFT (12)</b>", table_cell_bold),
            Paragraph("Projects audio energy onto the 12 musical semitone pitch classes (C, C#, D, etc.), capturing harmonic musicality.", table_cell_style),
            Paragraph("Detects harmonic warmth in Happy/Calm speech vs discordant roughness in Angry/Disgust speech.", table_cell_style)
        ],
        [
            Paragraph("<b>Mel Spectrogram (128)</b>", table_cell_bold),
            Paragraph("A visual heat map showing how energy across 128 non-linear frequency bands changes over time on a human-perceived scale.", table_cell_style),
            Paragraph("Crucial for catching rapid pitch changes, loudness spikes, and vocal vibrancy across time.", table_cell_style)
        ],
        [
            Paragraph("<b>Pitch (F0 in Hz)</b>", table_cell_bold),
            Paragraph("The fundamental vibration speed of the vocal cords. Measured with the probabilistic YIN (pYIN) algorithm.", table_cell_style),
            Paragraph("High & bouncy in Happy/Surprised (200-350 Hz); lower & flat in Sad/Neutral (90-140 Hz).", table_cell_style)
        ],
        [
            Paragraph("<b>RMS Energy (dBFS)</b>", table_cell_bold),
            Paragraph("Root Mean Square energy—measures true physical acoustic loudness and power in decibels.", table_cell_style),
            Paragraph("High loudness indicates high physiological arousal (Angry/Happy); low loudness indicates low arousal (Sad/Calm).", table_cell_style)
        ],
        [
            Paragraph("<b>Signal-to-Noise Ratio (SNR)</b>", table_cell_bold),
            Paragraph("Compares clear voice energy to background room hiss or static. Measured in decibels (dB).", table_cell_style),
            Paragraph("Audits recording quality. High SNR (>18 dB) guarantees trustworthy AI emotion predictions.", table_cell_style)
        ],
    ]
    dsp_table = Table(dsp_data, colWidths=[1.6 * inch, 3.75 * inch, 2.4 * inch])
    dsp_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), primary_color),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.5, border_color),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(dsp_table)
    story.append(Spacer(1, 10))

    # =========================================================================
    # SECTION 4: THE 3 MODELS EXPLAINED
    # =========================================================================
    story.append(Paragraph("4. The 3 Machine Learning & Deep Learning Models Compared", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=accent_indigo, spaceBefore=1, spaceAfter=6))

    story.append(Paragraph(
        "To provide a scientifically rigorous evaluation, the system compares three different algorithms on <b>800 unseen test recordings</b> using a strict <b>speaker-independent</b> split (meaning test actors never appeared during training):",
        body_style
    ))

    models_data = [
        [Paragraph("<b>Model Name</b>", table_header_style), Paragraph("<b>How It Thinks (Simple Analogy)</b>", table_header_style), Paragraph("<b>Test Accuracy</b>", table_header_style), Paragraph("<b>F1-Score</b>", table_header_style), Paragraph("<b>Speed</b>", table_header_style)],
        [
            Paragraph("<b>1D Convolutional Neural Network (CNN)</b><br/><i>Deep Learning</i>", table_cell_bold),
            Paragraph("Scans across 130 sequential time frames like a musical reader, learning how pitch and energy evolve second-by-second.", table_cell_style),
            Paragraph("<b>82.63% (Winner)</b>", table_cell_bold),
            Paragraph("<b>82.30%</b>", table_cell_bold),
            Paragraph("~18 ms", table_cell_style)
        ],
        [
            Paragraph("<b>Multi-Layer Perceptron (MLP)</b><br/><i>Neural Network</i>", table_cell_bold),
            Paragraph("Feed-forward neural network with 300 hidden neurons that learns complex non-linear combinations of the 180 averaged features.", table_cell_style),
            Paragraph("79.75%", table_cell_style),
            Paragraph("79.77%", table_cell_style),
            Paragraph("~2 ms", table_cell_style)
        ],
        [
            Paragraph("<b>Support Vector Machine (SVM)</b><br/><i>Classical ML</i>", table_cell_bold),
            Paragraph("Draws mathematical decision boundaries (hyperplanes using RBF kernel) separating the 8 emotions in 180-dimensional feature space.", table_cell_style),
            Paragraph("79.12%", table_cell_style),
            Paragraph("79.68%", table_cell_style),
            Paragraph("~4 ms", table_cell_style)
        ],
    ]
    models_table = Table(models_data, colWidths=[1.8 * inch, 3.35 * inch, 1.0 * inch, 0.9 * inch, 0.7 * inch])
    models_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), accent_indigo),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.5, border_color),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(models_table)

    story.append(Spacer(1, 6))
    callout_box = Table(
        [[Paragraph("💡 <b>Key Research Finding:</b> The 1D CNN achieved the highest accuracy (<b>82.63%</b>) because human emotion is sequential. When someone is angry, their voice doesn't just average higher volume—it starts sharp and spikes. Static models (SVM and MLP) average out time, while the 1D CNN listens to the journey of the speech wave over time.", callout_style)]],
        colWidths=[7.75 * inch]
    )
    callout_box.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#EFF6FF")),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor("#93C5FD")),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(callout_box)
    story.append(Spacer(1, 10))

    # =========================================================================
    # SECTION 5: COMPLETE DIRECTORY OF LIBRARIES & TOOLS
    # =========================================================================
    story.append(Paragraph("5. Complete Directory of Libraries and Tools Used", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=accent_indigo, spaceBefore=1, spaceAfter=6))
    story.append(Paragraph("Every library in this project was selected for a specific engineering reason:", body_style))

    tools_data = [
        [Paragraph("<b>Library / Tool</b>", table_header_style), Paragraph("<b>Category</b>", table_header_style), Paragraph("<b>Why We Used It (Plain English Justification)</b>", table_header_style)],
        [
            Paragraph("<b>Python 3.12</b>", table_cell_bold),
            Paragraph("Core Language", table_cell_style),
            Paragraph("Primary programming language powering AI, ML, DSP, data processing, and backend microservices.", table_cell_style)
        ],
        [
            Paragraph("<b>FastAPI</b>", table_cell_bold),
            Paragraph("Backend Framework", table_cell_style),
            Paragraph("Modern, high-performance web framework for building asynchronous REST APIs with auto-generated OpenAPI/Swagger documentation.", table_cell_style)
        ],
        [
            Paragraph("<b>Uvicorn</b>", table_cell_bold),
            Paragraph("ASGI Web Server", table_cell_style),
            Paragraph("Lightning-fast asynchronous server that runs FastAPI application threads programmatically.", table_cell_style)
        ],
        [
            Paragraph("<b>Pydantic v2</b>", table_cell_bold),
            Paragraph("Data Validation", table_cell_style),
            Paragraph("The security guard of the API. Validates, sanitizes, and normalizes email formats, password rules, confidence ranges, and JSON schemas before processing.", table_cell_style)
        ],
        [
            Paragraph("<b>Librosa</b>", table_cell_bold),
            Paragraph("Audio Signal Processing", table_cell_style),
            Paragraph("The 'ears' of the AI. Loads audio, resamples to 22.05 kHz, trims silences, and extracts MFCCs, Chroma, Mel Spectrograms, and pYIN pitch.", table_cell_style)
        ],
        [
            Paragraph("<b>SoundFile & NumPy</b>", table_cell_bold),
            Paragraph("Audio & Math", table_cell_style),
            Paragraph("Reads WAV bytes into high-speed numerical NumPy arrays and writes processed audio to disk without latency.", table_cell_style)
        ],
        [
            Paragraph("<b>TensorFlow / Keras</b>", table_cell_bold),
            Paragraph("Deep Learning", table_cell_style),
            Paragraph("Builds, trains, checkpoints, and executes the 1D Convolutional Neural Network (`cnn_model.keras`) over 130 acoustic frames.", table_cell_style)
        ],
        [
            Paragraph("<b>Scikit-Learn</b>", table_cell_bold),
            Paragraph("Classical Machine Learning", table_cell_style),
            Paragraph("Powers Support Vector Machine (`SVC`), Multi-Layer Perceptron (`MLPClassifier`), `StandardScaler`, and `LabelEncoder` pipelines.", table_cell_style)
        ],
        [
            Paragraph("<b>Google Gemini 2.5 Flash</b>", table_cell_bold),
            Paragraph("Generative AI LLM", table_cell_style),
            Paragraph("Translates complex acoustic DSP numbers (F0 pitch, RMS dB, SNR) into accessible, human-friendly explanations and 6-line diagnostic summaries.", table_cell_style)
        ],
        [
            Paragraph("<b>Fluxbase Cloud DB</b>", table_cell_bold),
            Paragraph("Cloud Database", table_cell_style),
            Paragraph("Managed relational cloud database storing user accounts (`users`) and audio prediction history (`prediction_history`) via secure REST SQL API.", table_cell_style)
        ],
        [
            Paragraph("<b>smtplib & email (MIME)</b>", table_cell_bold),
            Paragraph("Email Dispatch", table_cell_style),
            Paragraph("Dispatches Welcome Emails, Login Alerts, and formatted 6-line diagnostic reports via SSL (Port 465) with embedded CID neon logo.", table_cell_style)
        ],
        [
            Paragraph("<b>Bcrypt & PyJWT</b>", table_cell_bold),
            Paragraph("Security & Auth", table_cell_style),
            Paragraph("Hashes user passwords with 12 salt rounds (`bcrypt`) and signs stateless JSON Web Tokens (`HS256`) for secure 7-day session cookies.", table_cell_style)
        ],
        [
            Paragraph("<b>Next.js 14 (React 18)</b>", table_cell_bold),
            Paragraph("Frontend Framework", table_cell_style),
            Paragraph("App Router architecture providing responsive pages (`/dashboard`, `/predict`, `/analytics`, `/history`, `/login`).", table_cell_style)
        ],
        [
            Paragraph("<b>TypeScript</b>", table_cell_bold),
            Paragraph("Type Safety", table_cell_style),
            Paragraph("Adds strict compile-time type safety across all frontend components, preventing runtime frontend bugs.", table_cell_style)
        ],
        [
            Paragraph("<b>Tailwind CSS</b>", table_cell_bold),
            Paragraph("Styling / UI", table_cell_style),
            Paragraph("Utility-first styling powering the responsive dark-mode dashboard, glowing emotion badges, and responsive tables.", table_cell_style)
        ],
        [
            Paragraph("<b>Recharts & Lucide Icons</b>", table_cell_bold),
            Paragraph("Visualization", table_cell_style),
            Paragraph("Renders live animated probability distribution bar charts and UI icons for visual emotion feedback.", table_cell_style)
        ],
    ]
    tools_table = Table(tools_data, colWidths=[1.6 * inch, 1.4 * inch, 4.75 * inch])
    tools_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), primary_color),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.5, border_color),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 3.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3.5),
    ]))
    story.append(tools_table)
    story.append(Spacer(1, 10))

    # =========================================================================
    # SECTION 6: GEMINI AI EXPLAINER & 6-LINE REPORT
    # =========================================================================
    story.append(Paragraph("6. Gemini AI Explainer & The Standardized 6-Line Diagnostic Report", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=accent_indigo, spaceBefore=1, spaceAfter=6))

    story.append(Paragraph(
        "A major limitation of traditional AI systems is that they output only a dry label like <i>'Sad: 87%'</i> without explaining <b>why</b>. EmotiSound AI integrates <b>Google Gemini 2.5 Flash</b> with a specialized DSP persona to break down predictions across four capabilities:",
        body_style
    ))
    story.append(Paragraph("1. <b>Emotion Explainer:</b> Relates fundamental pitch ($F_0$), vocal energy, and spectral brightness directly to the primary emotion.", bullet_style))
    story.append(Paragraph("2. <b>Voice & Timeline Analyst:</b> Explains how the emotion shifted across opening, middle, and ending segments of the speech.", bullet_style))
    story.append(Paragraph("3. <b>Model Comparison:</b> Explains why 1D CNN, MLP, and SVM agreed or differed based on tabular vs temporal mechanics.", bullet_style))
    story.append(Paragraph("4. <b>Personalized Report:</b> Synthesizes an executive diagnostic summary.", bullet_style))

    story.append(Spacer(1, 4))
    story.append(Paragraph("Every prediction automatically generates a <b>Standardized 6-Line Diagnostic Report</b> formatted for email dispatch:", body_style))

    report_lines_data = [
        [Paragraph("<b>Line</b>", table_header_style), Paragraph("<b>Diagnostic Dimension</b>", table_header_style), Paragraph("<b>Example Content Produced by AI</b>", table_header_style)],
        [Paragraph("<b>Line 1</b>", table_cell_bold), Paragraph("Primary Classification & Confidence", table_cell_style), Paragraph("The recording was classified as <b>Happy with 87.4% confidence</b> via the 1D CNN model.", table_cell_style)],
        [Paragraph("<b>Line 2</b>", table_cell_bold), Paragraph("Acoustic Mechanics Profile", table_cell_style), Paragraph("Acoustic analysis shows elevated mean pitch (<b>234.5 Hz</b>), bright spectral centroid (<b>2,680 Hz</b>), and high vocal energy (<b>-16.2 dBFS</b>).", table_cell_style)],
        [Paragraph("<b>Line 3</b>", table_cell_bold), Paragraph("Chronological Timeline Dynamics", table_cell_style), Paragraph("Vocal onset began in a Neutral cadence before transitioning dynamically into elevated Happy intonation across the middle and final segments.", table_cell_style)],
        [Paragraph("<b>Line 4</b>", table_cell_bold), Paragraph("Multi-Model Architecture Audit", table_cell_style), Paragraph("1D CNN predicted Happy (87.4%), MLP predicted Happy (76.1%), and SVM predicted Neutral (42.0%), reflecting sequential vs static feature evaluation.", table_cell_style)],
        [Paragraph("<b>Line 5</b>", table_cell_bold), Paragraph("Signal Quality & SNR Audit", table_cell_style), Paragraph("Recording quality is rated High with an SNR of <b>26.8 dB</b>, <b>0.0% clipping distortion</b>, and optimal volume, ensuring high extraction reliability.", table_cell_style)],
        [Paragraph("<b>Line 6</b>", table_cell_bold), Paragraph("Personalized Synthesis & Takeaway", table_cell_style), Paragraph("Overall diagnostic synthesizes a genuine affective Happy profile under clean acoustic conditions, validating expressive vocal intent.", table_cell_style)],
    ]
    report_table = Table(report_lines_data, colWidths=[0.8 * inch, 2.3 * inch, 4.65 * inch])
    report_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), accent_indigo),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.5, border_color),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 3.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3.5),
    ]))
    story.append(report_table)

    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "🛡️ <b>Local Rule-Engine Fallback:</b> If internet is down or the Gemini API key is absent, an internal deterministic rule engine computes the exact same 6 lines using mathematically derived acoustic feature thresholds, ensuring the app <b>never crashes</b>.",
        callout_style
    ))
    story.append(Spacer(1, 10))

    # =========================================================================
    # SECTION 7: INTERVIEW & VIVA QUESTIONS AND ANSWERS (Q&A)
    # =========================================================================
    story.append(Paragraph("7. Comprehensive Viva & Technical Interview Questions & Answers", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=accent_indigo, spaceBefore=1, spaceAfter=6))
    story.append(Paragraph("Here are the most frequently asked questions during project defense and technical interviews, with exact, easy-to-understand answers:", body_style))

    qa_list = [
        (
            "Q1: What is Speech Emotion Recognition (SER) and how does it differ from Speech-to-Text (ASR)?",
            "Speech-to-Text (ASR) asks <i>'WHAT words were spoken?'</i>, converting audio into text transcripts. Speech Emotion Recognition (SER) asks <i>'HOW were those words spoken?'</i>. SER ignores the dictionary meaning of words and focuses exclusively on acoustic prosody—vocal frequency, loudness, pitch contours, and tone—to identify the emotional state (Happy, Sad, Angry, etc.)."
        ),
        (
            "Q2: Why can't we just feed raw audio waveforms directly into machine learning models?",
            "A raw audio wave is just a 1D array of thousands of amplitude numbers (e.g. 66,150 numbers for a 3-second recording). These raw numbers are extremely noisy, sensitive to microphone placement, and convey very little pattern to a standard classifier. Feature extraction transforms raw sound waves into frequency representations (like MFCCs and Mel Spectrograms) that model how human ears perceive pitch, timbre, and energy."
        ),
        (
            "Q3: What are MFCCs and why are they so widely used in speech processing?",
            "MFCC stands for Mel-Frequency Cepstral Coefficients. They represent the acoustic filter of the human vocal tract (how throat, mouth, and tongue shape sound). They are calculated by taking the Fourier Transform of audio, mapping the powers onto the non-linear Mel scale (which mirrors how human ears hear pitch differences better at lower frequencies than higher frequencies), taking the log, and applying the Discrete Cosine Transform (DCT). 40 MFCCs compress massive audio data into essential phonetic and emotional features."
        ),
        (
            "Q4: Why did the 1D Convolutional Neural Network (CNN) outperform SVM and MLP?",
            "Because speech emotion is fundamentally sequential and changes over time. When extracting features for SVM and MLP, we average the 180 features across the whole recording, losing the chronological sequence. 1D CNN preserves all 130 sequential time frames and slides convolutional filters over them, detecting temporal transitions like sudden volume bursts in Anger or gradual downward pitch slides in Sadness."
        ),
        (
            "Q5: What is a 'speaker-independent' dataset split and why was it necessary?",
            "In many amateur speech projects, recordings from all speakers are randomly shuffled into training and test sets. When that happens, the model memorizes the unique vocal pitch/timbre of a specific person rather than general emotion features—causing artificially inflated 98% accuracy that fails completely on new voices. In our project, we used a strict speaker-independent split: test recordings come from actors who never appeared in the training set, proving the model generalizes to brand new strangers."
        ),
        (
            "Q6: What datasets were used and where were they obtained?",
            "We used two renowned research datasets: (1) RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song), containing 1,440 recordings by 24 professional actors downloaded from Zenodo (CERN), and (2) TESS (Toronto Emotional Speech Set), containing 2,800 recordings by 2 actresses downloaded from Hugging Face. Together, they provide 4,240 standardized audio clips across 8 emotion classes."
        ),
        (
            "Q7: Why did we enforce a fixed duration of exactly 3.0 seconds (66,150 samples)?",
            "Neural networks (like 1D CNN) require fixed tensor dimensions for batch matrix multiplication. At 22,050 Hz sampling rate, 3 seconds equals exactly 66,150 samples. Clips longer than 3 seconds are center-cropped to capture the most expressive middle speech, while shorter clips are padded with reflection so every sample enters the model in uniform shape."
        ),
        (
            "Q8: What is Pre-Emphasis Filtering and why is it used?",
            "In human vocal production, high-frequency sounds (like consonants 's', 't', 'f') naturally radiate with less energy than low-frequency vowel resonances. Pre-emphasis applies a simple high-pass filter ($y[n] = x[n] - 0.97 \cdot x[n-1]$) that boosts high frequencies, preventing high-frequency emotional cues from being drowned out by low-frequency energy."
        ),
        (
            "Q9: How does Pydantic v2 enhance security and reliability in this project?",
            "Pydantic v2 acts as the API gatekeeper. It automatically validates all incoming requests at the FastAPI boundary: validating email format via `EmailStr`, enforcing password lengths (min 6 chars), clamping confidence scores to [0.0, 100.0], validating model names against an allowed Enum (`CNN`, `SVM`, `MLP`), and rejecting invalid payloads with clean HTTP 422 error messages before bad data can touch the database or AI models."
        ),
        (
            "Q10: What is Signal-to-Noise Ratio (SNR) and how does background noise affect emotion predictions?",
            "Signal-to-Noise Ratio (SNR), measured in decibels (dB), compares the volume of spoken voice to ambient background noise (room hum, computer fans, traffic). When SNR is low (<10 dB), background noise corrupts high-frequency spectral centroids and MFCCs, which can cause neutral speech to be falsely classified as fearful or angry. Our system audits SNR and warns the user if audio quality is degraded."
        ),
        (
            "Q11: How does the Google Gemini integration work without crashing if offline?",
            "The backend initializes Google Gemini 2.5 Flash with a specialized system instruction defining the 'Acoustic Intelligence Assistant' persona. The prompt includes the detected emotion, confidence score, pitch, RMS dB, SNR, and timeline. The response is parsed and validated using a Pydantic schema (`GeminiExplanationSchema`). If the API key is missing or network fails, an internal deterministic rule engine synthesizes the exact same 6 lines locally so the system is 100% fault-tolerant."
        ),
        (
            "Q12: How does the SMTP email notification embed the project logo without external hosting?",
            "Instead of linking to an external image URL (which email clients like Gmail and Outlook frequently block), the backend attaches the local logo image directly using MIME multipart (`Content-ID: <project_logo>`). The HTML email references it via `src=\"cid:project_logo\"`. This ensures the logo displays immediately and securely across all email clients without relying on external CDNs."
        ),
        (
            "Q13: What cloud database is used and how does the backend communicate with it?",
            "The project uses Fluxbase Cloud Database (a managed cloud PostgreSQL/MySQL database). Communication happens over HTTP REST API (`POST https://fluxbase.vercel.app/api/execute-sql`) using Bearer API Key authentication, storing user records in `users` and prediction results in `prediction_history`."
        ),
        (
            "Q14: What is the ethical disclaimer of Speech Emotion Recognition?",
            "Acoustic Speech Emotion Recognition analyzes vocal cadence, intonation, and frequency—it does NOT read minds or verify internal psychological states. Someone can speak with enthusiastic acoustic cadence while feeling depressed, or speak calmly during immense inner stress. The app clearly displays this disclaimer across all views to prevent misinterpretation in medical, legal, or employment contexts."
        ),
    ]

    for q, a in qa_list:
        story.append(Paragraph(q, q_style))
        story.append(Paragraph(a, a_style))

    # =========================================================================
    # FOOTER SUMMARY BOX
    # =========================================================================
    story.append(Spacer(1, 10))
    summary_box_data = [
        [
            Paragraph(
                "<b>🎓 Summary for Project Presentation / Viva:</b><br/>"
                "• <b>Problem:</b> Classifying human vocal emotion across 8 classes from audio recordings.<br/>"
                "• <b>Datasets:</b> 4,240 audio files from RAVDESS & TESS with speaker-independent validation.<br/>"
                "• <b>Key Technology:</b> Librosa (DSP), 1D CNN (TensorFlow, 82.63% test accuracy), SVM & MLP (Scikit-Learn).<br/>"
                "• <b>Innovation:</b> Google Gemini 2.5 Flash acoustic intelligence with automated 6-line diagnostic email reporting.<br/>"
                "• <b>Full-Stack:</b> FastAPI backend with Pydantic v2 validation + Next.js 14 responsive web dashboard.",
                table_cell_style
            )
        ]
    ]
    summary_box = Table(summary_box_data, colWidths=[7.75 * inch])
    summary_box.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
        ('BOX', (0, 0), (-1, -1), 1, accent_indigo),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('LEFTPADDING', (0, 0), (-1, -1), 12),
        ('RIGHTPADDING', (0, 0), (-1, -1), 12),
    ]))
    story.append(summary_box)

    # Build PDF with dynamic page numbering
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[SUCCESS] PDF Guide generated successfully at: {output_path}")


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "Speech_Emotion_Recognition_End_to_End_Guide.pdf"
    create_pdf(str(target))
