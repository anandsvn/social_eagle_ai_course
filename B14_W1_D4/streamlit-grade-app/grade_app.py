import re
import pandas as pd
import streamlit as st

DUMMY_NAMES = {
    "abc", "abcd", "abcde", "xyz", "test", "testing", "asdf", "qwerty",
    "name", "student", "sample", "dummy", "none", "null", "na"
}

GRADE_INFO = {
    "A": {"range": "90 – 100", "color": "#10b981", "bg": "rgba(16, 185, 129, 0.14)", "label": "Excellent"},
    "B": {"range": "80 – 89",  "color": "#3b82f6", "bg": "rgba(59, 130, 246, 0.14)", "label": "Very Good"},
    "C": {"range": "70 – 79",  "color": "#f59e0b", "bg": "rgba(245, 158, 11, 0.14)", "label": "Good"},
    "D": {"range": "60 – 69",  "color": "#f97316", "bg": "rgba(249, 115, 22, 0.14)", "label": "Satisfactory"},
    "E": {"range": "0 – 59",   "color": "#ef4444", "bg": "rgba(239, 68, 68, 0.14)",  "label": "Needs Improvement"},
}


def get_grade(mark: float) -> str:
    if mark >= 90:
        return "A"
    elif mark >= 80:
        return "B"
    elif mark >= 70:
        return "C"
    elif mark >= 60:
        return "D"
    return "E"


def validate_name(name: str) -> tuple[bool, str]:
    """Validate student or father name and return (is_valid, error_message)."""
    cleaned = " ".join(name.strip().split())
    if not cleaned:
        return False, "Name cannot be empty."

    if not re.fullmatch(r"[A-Za-z.\s]+", cleaned):
        return False, "Invalid name. Use only letters, spaces, or '.' for initials."

    letters_only = re.sub(r"[^A-Za-z]", "", cleaned).lower()
    if len(letters_only) < 2 or letters_only in DUMMY_NAMES or len(set(letters_only)) == 1:
        return False, f"'{cleaned}' is not a valid name. Please enter a real name."

    return True, ""


def normalize_name(name: str) -> str:
    return " ".join(name.replace(".", " ").lower().split())


def name_exists(name: str, students: list[dict]) -> bool:
    normalized = normalize_name(name)
    return any(normalize_name(s["name"]) == normalized for s in students)


def format_mark(mark: float) -> int | float:
    return int(mark) if float(mark).is_integer() else round(float(mark), 2)


def init_state() -> None:
    if "students" not in st.session_state:
        st.session_state.students = []
    if "next_roll_no" not in st.session_state:
        st.session_state.next_roll_no = 1
    if "last_message" not in st.session_state:
        st.session_state.last_message = None
    if "clear_form" not in st.session_state:
        st.session_state.clear_form = False


def add_student_record(name: str, mark: float) -> dict:
    roll_no = st.session_state.next_roll_no
    st.session_state.next_roll_no += 1
    clean_mark = format_mark(mark)
    grade = get_grade(clean_mark)
    record = {
        "roll_no": roll_no,
        "name": name,
        "mark": clean_mark,
        "grade": grade,
    }
    st.session_state.students.append(record)
    return record


def load_sample_students() -> None:
    samples = [
        ("Priya S.", 94),
        ("Arjun Kumar", 86),
        ("Meera Nair", 78),
        ("Karthik R.", 64),
        ("Divya Menon", 91),
        ("Rahul Verma", 55),
    ]
    for name, mark in samples:
        if not name_exists(name, st.session_state.students):
            add_student_record(name, mark)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .hero-banner {
            background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #ec4899 100%);
            padding: 1.6rem 2rem;
            border-radius: 16px;
            color: #ffffff;
            margin-bottom: 1.4rem;
            box-shadow: 0 10px 25px -5px rgba(79, 70, 229, 0.35);
        }
        .hero-banner h1 {
            margin: 0;
            font-size: 2rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #ffffff;
        }
        .hero-banner p {
            margin: 0.35rem 0 0 0;
            font-size: 0.98rem;
            opacity: 0.92;
            color: #f8fafc;
        }
        .kpi-card {
            background: var(--secondary-background-color);
            border: 1px solid rgba(128, 128, 128, 0.18);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.7;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 800;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.78rem;
            opacity: 0.68;
            margin-top: 0.2rem;
        }
        .grade-pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.82rem;
        }
        .scale-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.38rem 0.55rem;
            border-radius: 8px;
            margin-bottom: 0.35rem;
            font-size: 0.86rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## 🎓 Grade App")
        st.caption("Student Mark & Grade Manager")
        st.divider()

        st.markdown("### 📊 Grading Scale")
        for grade, info in GRADE_INFO.items():
            st.markdown(
                f"""
                <div class="scale-row" style="background:{info['bg']}; border-left: 4px solid {info['color']};">
                    <span><strong style="color:{info['color']};">Grade {grade}</strong> · {info['label']}</span>
                    <span style="font-weight:600;">{info['range']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown("### ⚡ Quick Actions")
        if st.button("✨ Load Sample Class", use_container_width=True):
            load_sample_students()
            st.session_state.last_message = ("success", "Sample students loaded!")
            st.rerun()

        if st.session_state.students:
            df_export = pd.DataFrame(st.session_state.students)
            df_export.columns = ["Roll No", "Name", "Mark", "Grade"]
            csv_data = df_export.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Export Results (CSV)",
                data=csv_data,
                file_name="student_grades.csv",
                mime="text/csv",
                use_container_width=True,
            )

            if st.button("🗑️ Clear All Students", use_container_width=True):
                st.session_state.students = []
                st.session_state.next_roll_no = 1
                st.session_state.last_message = ("info", "All student records cleared.")
                st.rerun()


def render_kpis(students: list[dict]) -> None:
    total = len(students)
    if total > 0:
        marks = [s["mark"] for s in students]
        avg = f"{sum(marks) / total:.1f}"
        highest = f"{max(marks)}"
        lowest = f"{min(marks)}"
        top_grades = sum(1 for s in students if s["grade"] == "A")
        pass_count = sum(1 for s in students if s["mark"] >= 60)
        pass_rate = f"{(pass_count / total) * 100:.0f}% pass rate"
    else:
        avg = "—"
        highest = "—"
        lowest = "—"
        top_grades = 0
        pass_rate = "No records yet"

    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        (c1, "Total Students", str(total), pass_rate, "#6366f1"),
        (c2, "Class Average", avg, "Out of 100", "#3b82f6"),
        (c3, "Highest Mark", highest, "Top score", "#10b981"),
        (c4, "Lowest Mark", lowest, "Minimum score", "#f59e0b"),
        (c5, "Grade A Count", str(top_grades), "90+ marks", "#ec4899"),
    ]
    for col, label, value, sub, accent in cards:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top: 3px solid {accent};">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_add_student_panel() -> None:
    st.markdown("### ➕ Add Student")
    if st.session_state.clear_form:
        st.session_state.input_student_name = ""
        st.session_state.input_father_name = ""
        st.session_state.input_mark = None
        st.session_state.clear_form = False

    with st.container(border=True):
        raw_name = st.text_input(
            "Student Name",
            placeholder="e.g., Priya S.",
            key="input_student_name",
            help="Letters, spaces, and '.' for initials are allowed.",
        )

        cleaned_name = " ".join(raw_name.strip().split())
        is_duplicate = bool(cleaned_name) and name_exists(cleaned_name, st.session_state.students)

        father_name = ""
        if is_duplicate:
            st.warning(
                f"A student named **'{cleaned_name}'** already exists. "
                "Please enter their father's name to distinguish them."
            )
            father_name = st.text_input(
                f"Father's Name for {cleaned_name}",
                placeholder="e.g., Sundar",
                key="input_father_name",
            )

        mark = st.number_input(
            "Mark (0 – 100)",
            min_value=0.0,
            max_value=100.0,
            value=None,
            step=1.0,
            format="%.1f",
            placeholder="Enter mark (0 – 100)",
            key="input_mark",
        )

        if mark is not None:
            preview_grade = get_grade(mark)
            g_info = GRADE_INFO[preview_grade]
            grade_preview_html = (
                f"<span class='grade-pill' style='color:{g_info['color']}; background:{g_info['bg']};'>"
                f"Grade {preview_grade} · {g_info['label']}</span>"
            )
        else:
            grade_preview_html = "<span style='opacity:0.65;'>Enter a mark to preview</span>"

        st.markdown(
            f"""
            <div style="margin: 0.35rem 0 0.85rem 0; font-size: 0.9rem;">
                Predicted Grade: {grade_preview_html}
                <span style="opacity:0.7; margin-left:0.5rem;">(Next Roll No: #{st.session_state.next_roll_no})</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("Add Student", type="primary", use_container_width=True):
            valid_name, err_msg = validate_name(raw_name)
            if not valid_name:
                st.error(err_msg)
                return

            if mark is None:
                st.error("Please enter a mark between 0 and 100.")
                return

            final_name = cleaned_name
            extra_note = ""

            if is_duplicate:
                valid_father, father_err = validate_name(father_name)
                if not valid_father:
                    st.error(f"Father's name error: {father_err}")
                    return
                cleaned_father = " ".join(father_name.strip().split())
                final_name = f"{cleaned_name} {cleaned_father}"
                if name_exists(final_name, st.session_state.students):
                    extra_note = (
                        f" Note: '{final_name}' already exists, "
                        "but a unique Roll No distinguishes them."
                    )

            record = add_student_record(final_name, mark)
            st.session_state.last_message = (
                "success",
                f"Added **{record['name']}** (Roll No: `{record['roll_no']}`, "
                f"Mark: `{record['mark']}` — Grade **{record['grade']}**).{extra_note}",
            )
            st.session_state.clear_form = True
            st.rerun()


def render_results_panel() -> None:
    st.markdown("### 📋 Student Results & Analytics")
    students = st.session_state.students

    if not students:
        with st.container(border=True):
            st.info(
                "No students added yet. Use the **Add Student** form on the left "
                "or click **✨ Load Sample Class** in the sidebar to preview the dashboard."
            )
        return

    tab_roster, tab_analytics = st.tabs(["📑 Class Roster", "📈 Grade Distribution & Insights"])

    with tab_roster:
        f1, f2, f3 = st.columns([2, 2, 1.5])
        with f1:
            search_query = st.text_input(
                "Search",
                placeholder="Search by name or roll no...",
                label_visibility="collapsed",
            )
        with f2:
            grade_filter = st.multiselect(
                "Filter by Grade",
                options=["A", "B", "C", "D", "E"],
                default=["A", "B", "C", "D", "E"],
                label_visibility="collapsed",
            )
        with f3:
            sort_by = st.selectbox(
                "Sort by",
                options=["Roll No (Asc)", "Mark (High → Low)", "Mark (Low → High)", "Name (A → Z)"],
                label_visibility="collapsed",
            )

        filtered = [
            s for s in students
            if s["grade"] in grade_filter
            and (
                not search_query.strip()
                or search_query.strip().lower() in s["name"].lower()
                or search_query.strip() in str(s["roll_no"])
            )
        ]

        if sort_by == "Mark (High → Low)":
            filtered.sort(key=lambda s: s["mark"], reverse=True)
        elif sort_by == "Mark (Low → High)":
            filtered.sort(key=lambda s: s["mark"])
        elif sort_by == "Name (A → Z)":
            filtered.sort(key=lambda s: s["name"].lower())
        else:
            filtered.sort(key=lambda s: s["roll_no"])

        if not filtered:
            st.warning("No students match your current search or grade filter.")
        else:
            df = pd.DataFrame(filtered)
            df.columns = ["Roll No", "Name", "Mark", "Grade"]
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Roll No": st.column_config.NumberColumn("Roll No", format="#%d", width="small"),
                    "Name": st.column_config.TextColumn("Student Name", width="medium"),
                    "Mark": st.column_config.ProgressColumn(
                        "Mark",
                        help="Score out of 100",
                        format="%.1f",
                        min_value=0,
                        max_value=100,
                    ),
                    "Grade": st.column_config.TextColumn("Grade", width="small"),
                },
            )

        with st.expander("🗑️ Remove a Student"):
            options = {f"#{s['roll_no']} — {s['name']} ({s['mark']} / Grade {s['grade']})": s["roll_no"] for s in students}
            selected_label = st.selectbox("Select student to remove", options=list(options.keys()))
            if st.button("Remove Selected Student", type="secondary"):
                target_roll = options[selected_label]
                st.session_state.students = [s for s in students if s["roll_no"] != target_roll]
                st.session_state.last_message = ("info", f"Removed student with Roll No #{target_roll}.")
                st.rerun()

    with tab_analytics:
        grade_counts = {g: 0 for g in ["A", "B", "C", "D", "E"]}
        for s in students:
            grade_counts[s["grade"]] += 1

        chart_df = pd.DataFrame({
            "Grade": list(grade_counts.keys()),
            "Students": list(grade_counts.values()),
        }).set_index("Grade")

        st.bar_chart(chart_df, color="#6366f1", use_container_width=True)

        top_student = max(students, key=lambda s: s["mark"])
        low_student = min(students, key=lambda s: s["mark"])
        col_a, col_b = st.columns(2)
        with col_a:
            st.success(
                f"🏆 **Top Performer:** {top_student['name']} "
                f"(Roll #{top_student['roll_no']}) — **{top_student['mark']}** (Grade {top_student['grade']})"
            )
        with col_b:
            st.info(
                f"📌 **Needs Attention:** {low_student['name']} "
                f"(Roll #{low_student['roll_no']}) — **{low_student['mark']}** (Grade {low_student['grade']})"
            )


def main() -> None:
    st.set_page_config(
        page_title="Grade App — Student Mark & Grade Manager",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()
    inject_custom_css()
    render_sidebar()

    st.markdown(
        """
        <div class="hero-banner">
            <h1>🎓 Grade App</h1>
            <p>Manage student marks, handle duplicate names automatically, and explore live class analytics.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.last_message:
        msg_type, msg_text = st.session_state.last_message
        getattr(st, msg_type)(msg_text)
        st.session_state.last_message = None

    render_kpis(st.session_state.students)
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1, 1.85], gap="large")
    with left_col:
        render_add_student_panel()
    with right_col:
        render_results_panel()


if __name__ == "__main__":
    main()
