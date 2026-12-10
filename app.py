from pathlib import Path
import io
import sqlite3
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "StudentPerformanceFactors - StudentPerformanceFactors (1).csv"
DB_FILE = BASE_DIR / "student_performance.db"

st.set_page_config(
    page_title="Student Performance Analytics and Management System",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Data Loading & Preprocessing Helpers (Module 1)
# ---------------------------------------------------------------------------
@st.cache_data
def load_raw_data():
    """Load the raw dataset from the provided CSV file."""
    return pd.read_csv(CSV_FILE)


def clean_and_enrich_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and create Study_Efficiently & Performance_Category."""
    df = raw_df.copy()

    # Fill missing values: mode for text/categorical columns, median for numeric
    for col in df.columns:
        if df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])

    df["Study_Efficiently"] = np.round(
        np.where(df["Hours_Studied"] > 0, df["Exam_Score"] / df["Hours_Studied"], 0.0),
        2,
    )

    conditions = [
        df["Exam_Score"] >= 80,
        (df["Exam_Score"] >= 60) & (df["Exam_Score"] <= 79),
        df["Exam_Score"] < 60,
    ]
    choices = ["Excellent", "Good", "Needs Improvement"]
    df["Performance_Category"] = np.select(conditions, choices, default="Needs Improvement")

    return df


def compute_efficiency_and_category(hours_studied: float, exam_score: float):
    """Compute Study_Efficiently and Performance_Category for a single record."""
    efficiency = round(exam_score / hours_studied, 2) if hours_studied > 0 else 0.0
    if exam_score >= 80:
        category = "Excellent"
    elif exam_score >= 60:
        category = "Good"
    else:
        category = "Needs Improvement"
    return efficiency, category


# ---------------------------------------------------------------------------
# SQLite Database Helpers (Module 3)
# ---------------------------------------------------------------------------
def get_connection():
    """Create and return a connection to the SQLite database."""
    return sqlite3.connect(DB_FILE)


def init_db(df: pd.DataFrame, force_reset: bool = False):
    """Create the student table and populate it from the CSV if empty."""
    conn = get_connection()
    cur = conn.cursor()

    if force_reset:
        cur.execute("DROP TABLE IF EXISTS student")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS student (
            Student_ID INTEGER PRIMARY KEY AUTOINCREMENT,
            Gender TEXT,
            Age INTEGER,
            Hours_Studied INTEGER,
            Attendance INTEGER,
            Exam_Score INTEGER,
            Parental_Involvement TEXT,
            Access_to_Resources TEXT,
            Extracurricular_Activities TEXT,
            Sleep_Hours INTEGER,
            Previous_Scores INTEGER,
            Motivation_Level TEXT,
            Internet_Access TEXT,
            Tutoring_Sessions INTEGER,
            Family_Income TEXT,
            Teacher_Quality TEXT,
            School_Type TEXT,
            Peer_Influence TEXT,
            Physical_Activity INTEGER,
            Learning_Disabilities TEXT,
            Parental_Education_Level TEXT,
            Distance_from_Home TEXT,
            Study_Efficiently REAL,
            Performance_Category TEXT
        )
        """
    )

    cur.execute("SELECT COUNT(*) FROM student")
    row_count = cur.fetchone()[0]

    if row_count == 0:
        cols = [
            "Gender",
            "Hours_Studied",
            "Attendance",
            "Exam_Score",
            "Parental_Involvement",
            "Access_to_Resources",
            "Extracurricular_Activities",
            "Sleep_Hours",
            "Previous_Scores",
            "Motivation_Level",
            "Internet_Access",
            "Tutoring_Sessions",
            "Family_Income",
            "Teacher_Quality",
            "School_Type",
            "Peer_Influence",
            "Physical_Activity",
            "Learning_Disabilities",
            "Parental_Education_Level",
            "Distance_from_Home",
            "Study_Efficiently",
            "Performance_Category",
        ]
        # Insert CSV rows with Age=None (Age is not present in the original CSV)
        records = [
            (
                row[0],
                None,
                int(row[1]),
                int(row[2]),
                int(row[3]),
                row[4],
                row[5],
                row[6],
                int(row[7]),
                int(row[8]),
                row[9],
                row[10],
                int(row[11]),
                row[12],
                row[13],
                row[14],
                row[15],
                int(row[16]),
                row[17],
                row[18],
                row[19],
                float(row[20]),
                row[21],
            )
            for row in df[cols].itertuples(index=False, name=None)
        ]

        cur.executemany(
            """
            INSERT INTO student (
                Gender, Age, Hours_Studied, Attendance, Exam_Score,
                Parental_Involvement, Access_to_Resources, Extracurricular_Activities,
                Sleep_Hours, Previous_Scores, Motivation_Level, Internet_Access,
                Tutoring_Sessions, Family_Income, Teacher_Quality, School_Type,
                Peer_Influence, Physical_Activity, Learning_Disabilities,
                Parental_Education_Level, Distance_from_Home,
                Study_Efficiently, Performance_Category
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )

    conn.commit()
    conn.close()


def fetch_all_students() -> pd.DataFrame:
    """Read all student records from SQLite."""
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM student ORDER BY Student_ID DESC", conn)
    conn.close()
    return df


def fetch_student_by_id(student_id: int) -> pd.DataFrame:
    """Search for a student record by Student_ID using a parameterized query."""
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT * FROM student WHERE Student_ID = ?",
        conn,
        params=(student_id,),
    )
    conn.close()
    return df


def insert_student(
    gender: str,
    age: int,
    hours_studied: int,
    attendance: int,
    exam_score: int,
    parental_involvement: str,
    access_to_resources: str,
    motivation_level: str,
) -> int:
    """Insert a new student record using a parameterized query and return Student_ID."""
    efficiency, category = compute_efficiency_and_category(hours_studied, exam_score)
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO student (
            Gender, Age, Hours_Studied, Attendance, Exam_Score,
            Parental_Involvement, Access_to_Resources, Motivation_Level,
            Study_Efficiently, Performance_Category
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            gender,
            age,
            hours_studied,
            attendance,
            exam_score,
            parental_involvement,
            access_to_resources,
            motivation_level,
            efficiency,
            category,
        ),
    )
    new_id = cur.lastrowid
    conn.commit()
    conn.close()
    return new_id


def update_student(
    student_id: int,
    gender: str,
    age: int,
    hours_studied: int,
    attendance: int,
    exam_score: int,
    parental_involvement: str,
    access_to_resources: str,
    motivation_level: str,
) -> int:
    """Update an existing student record by Student_ID using a parameterized query."""
    efficiency, category = compute_efficiency_and_category(hours_studied, exam_score)
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE student
        SET Gender = ?,
            Age = ?,
            Hours_Studied = ?,
            Attendance = ?,
            Exam_Score = ?,
            Parental_Involvement = ?,
            Access_to_Resources = ?,
            Motivation_Level = ?,
            Study_Efficiently = ?,
            Performance_Category = ?
        WHERE Student_ID = ?
        """,
        (
            gender,
            age,
            hours_studied,
            attendance,
            exam_score,
            parental_involvement,
            access_to_resources,
            motivation_level,
            efficiency,
            category,
            student_id,
        ),
    )
    affected = cur.rowcount
    conn.commit()
    conn.close()
    return affected


def delete_student(student_id: int) -> int:
    """Delete a student record by Student_ID using a parameterized query."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM student WHERE Student_ID = ?", (student_id,))
    affected = cur.rowcount
    conn.commit()
    conn.close()
    return affected


# ---------------------------------------------------------------------------
# App Setup
# ---------------------------------------------------------------------------
raw_df = load_raw_data()
df = clean_and_enrich_data(raw_df)
init_db(df)

st.title("Student Performance Analytics and Management System")

module = st.sidebar.radio(
    "Select Module",
    [
        "1. NumPy & Pandas Analysis",
        "2. Data Exploration & Visualization",
        "3. SQLite Database & CRUD",
    ],
)

# ===========================================================================
# MODULE 1: NumPy and Pandas
# ===========================================================================
if module == "1. NumPy & Pandas Analysis":
    st.header("Module 1: NumPy and Pandas Analysis")

    st.subheader("1. First 10 Student Records")
    st.dataframe(raw_df.head(10), width="stretch")

    st.subheader("2. Dataset Info")
    st.write(f"**Shape:** {raw_df.shape[0]} rows, {raw_df.shape[1]} columns")
    buffer = io.StringIO()
    raw_df.info(buf=buffer)
    st.code(buffer.getvalue(), language="text")

    st.subheader("3. Missing Values Identification & Handling")
    st.write("Missing values in categorical columns are filled using each column's **mode**.")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Before Handling Missing Values**")
        missing_before = raw_df.isnull().sum().reset_index()
        missing_before.columns = ["Column", "Missing Count"]
        st.dataframe(missing_before, width="stretch", hide_index=True)

    with col2:
        st.write("**After Handling Missing Values**")
        missing_after = df.isnull().sum().reset_index()
        missing_after.columns = ["Column", "Missing Count"]
        st.dataframe(missing_after, width="stretch", hide_index=True)

    st.subheader("4. NumPy Statistical Calculations")
    exam_scores = df["Exam_Score"].to_numpy()
    hours_studied = df["Hours_Studied"].to_numpy()

    mean_score = float(np.mean(exam_scores))
    median_score = float(np.median(exam_scores))
    std_score = float(np.std(exam_scores))
    min_hours = int(np.min(hours_studied))
    max_hours = int(np.max(hours_studied))
    above_80_count = int(np.sum(exam_scores > 80))

    m1, m2, m3 = st.columns(3)
    m1.metric("Mean Exam Score", f"{mean_score:.2f}")
    m2.metric("Median Exam Score", f"{median_score:.2f}")
    m3.metric("Std Dev of Exam Score", f"{std_score:.2f}")

    m4, m5, m6 = st.columns(3)
    m4.metric("Min Hours Studied", f"{min_hours}")
    m5.metric("Max Hours Studied", f"{max_hours}")
    m6.metric("Students Scoring Above 80", f"{above_80_count}")

    st.subheader("5. New Derived Columns")
    st.write(
        "- **Study_Efficiently**: Ratio of `Exam_Score` to `Hours_Studied`\n"
        "- **Performance_Category**: `Excellent` (>= 80), `Good` (60 to 79), `Needs Improvement` (< 60)"
    )
    st.dataframe(
        df[["Hours_Studied", "Exam_Score", "Study_Efficiently", "Performance_Category"]].head(10),
        width="stretch",
    )

    category_counts = df["Performance_Category"].value_counts().reset_index()
    category_counts.columns = ["Performance_Category", "Student_Count"]
    st.dataframe(category_counts, width="stretch", hide_index=True)


# ===========================================================================
# MODULE 2: Data Exploration and Visualization
# ===========================================================================
elif module == "2. Data Exploration & Visualization":
    st.header("Module 2: Data Exploration and Visualization")

    st.subheader("Filters")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        gender_options = sorted(df["Gender"].unique().tolist())
        selected_gender = st.multiselect("Gender", gender_options, default=gender_options)
    with f2:
        parental_options = sorted(df["Parental_Involvement"].unique().tolist())
        selected_parental = st.multiselect(
            "Parental Involvement", parental_options, default=parental_options
        )
    with f3:
        resource_options = sorted(df["Access_to_Resources"].unique().tolist())
        selected_resources = st.multiselect(
            "Access to Resources", resource_options, default=resource_options
        )
    with f4:
        motivation_options = sorted(df["Motivation_Level"].unique().tolist())
        selected_motivation = st.multiselect(
            "Motivation Level", motivation_options, default=motivation_options
        )

    filtered_df = df[
        df["Gender"].isin(selected_gender)
        & df["Parental_Involvement"].isin(selected_parental)
        & df["Access_to_Resources"].isin(selected_resources)
        & df["Motivation_Level"].isin(selected_motivation)
    ]

    if filtered_df.empty:
        st.warning("No records match the selected filters. Please select at least one option per filter.")
    else:
        st.subheader("Overall Student Statistics")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Filtered Students", f"{len(filtered_df)}")
        s2.metric("Avg Exam Score", f"{filtered_df['Exam_Score'].mean():.2f}")
        s3.metric("Avg Attendance (%)", f"{filtered_df['Attendance'].mean():.2f}")
        s4.metric("Avg Study Hours", f"{filtered_df['Hours_Studied'].mean():.2f}")

        st.subheader("Visualizations")
        c1, c2 = st.columns(2)

        # 1. Bar chart: Average exam score based on gender
        with c1:
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            gender_avg = filtered_df.groupby("Gender")["Exam_Score"].mean()
            bar_colors = ["#4C78A8", "#F58518"][: len(gender_avg)]
            ax1.bar(gender_avg.index, gender_avg.values, color=bar_colors)
            ax1.set_title("Average Exam Score by Gender")
            ax1.set_xlabel("Gender")
            ax1.set_ylabel("Average Exam Score")
            ax1.set_ylim(0, max(gender_avg.values) + 10)
            for i, val in enumerate(gender_avg.values):
                ax1.text(i, val + 1, f"{val:.2f}", ha="center")
            st.pyplot(fig1)
            plt.close(fig1)

        # 2. Pie chart: Distribution across performance categories
        with c2:
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            cat_counts = filtered_df["Performance_Category"].value_counts()
            ax2.pie(
                cat_counts.values,
                labels=cat_counts.index,
                autopct="%1.1f%%",
                startangle=140,
            )
            ax2.set_title("Distribution of Performance Categories")
            st.pyplot(fig2)
            plt.close(fig2)

        c3, c4 = st.columns(2)

        # 3. Histogram: Distribution of examination scores
        with c3:
            fig3, ax3 = plt.subplots(figsize=(6, 4))
            ax3.hist(filtered_df["Exam_Score"], bins=20, color="#54A24B", edgecolor="black")
            ax3.set_title("Distribution of Exam Scores")
            ax3.set_xlabel("Exam Score")
            ax3.set_ylabel("Number of Students")
            st.pyplot(fig3)
            plt.close(fig3)

        # 4. Scatter plot: Hours studied vs Exam score
        with c4:
            fig4, ax4 = plt.subplots(figsize=(6, 4))
            ax4.scatter(
                filtered_df["Hours_Studied"],
                filtered_df["Exam_Score"],
                alpha=0.5,
                color="#E45756",
            )
            ax4.set_title("Hours Studied vs Exam Score")
            ax4.set_xlabel("Hours Studied")
            ax4.set_ylabel("Exam Score")
            st.pyplot(fig4)
            plt.close(fig4)

        st.subheader("Comparative Summary: Average Exam Score by Parental Involvement")
        summary_table = (
            filtered_df.groupby("Parental_Involvement")["Exam_Score"]
            .agg(Student_Count="count", Average_Exam_Score="mean")
            .reset_index()
        )
        summary_table["Average_Exam_Score"] = summary_table["Average_Exam_Score"].round(2)
        st.dataframe(summary_table, width="stretch", hide_index=True)

        st.subheader("Download Filtered Data")
        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered Student Data (CSV)",
            data=csv_bytes,
            file_name="filtered_student_performance.csv",
            mime="text/csv",
        )


# ===========================================================================
# MODULE 3: Database Programming and GUI (SQLite)
# ===========================================================================
else:
    st.header("Module 3: SQLite Database Management (CRUD)")

    with st.sidebar:
        st.markdown("---")
        if st.button("Reset Database from CSV"):
            init_db(df, force_reset=True)
            st.success("Database reset and reloaded from CSV.")

    tab_read, tab_create, tab_update, tab_delete = st.tabs(
        ["Read & Search", "Create Student", "Update Student", "Delete Student"]
    )

    # --- READ & SEARCH ---
    with tab_read:
        st.subheader("Search Student by Student ID")
        search_col1, search_col2 = st.columns([2, 1])
        with search_col1:
            search_id = st.number_input("Enter Student ID", min_value=1, step=1, key="search_id")
        with search_col2:
            st.write("")
            st.write("")
            search_clicked = st.button("Search Student")

        if search_clicked:
            result_df = fetch_student_by_id(int(search_id))
            if result_df.empty:
                st.warning(f"No student found with Student_ID = {int(search_id)}.")
            else:
                st.success(f"Record found for Student_ID = {int(search_id)}:")
                st.dataframe(result_df, width="stretch", hide_index=True)

        st.subheader("All Student Records (from SQLite)")
        records_count_placeholder = st.empty()
        records_table_placeholder = st.empty()

    # --- CREATE ---
    with tab_create:
        st.subheader("Add New Student Record")
        with st.form("create_student_form"):
            c1, c2 = st.columns(2)
            with c1:
                new_gender = st.selectbox("Gender", ["Male", "Female"])
                new_age = st.number_input("Age", min_value=10, max_value=60, value=20, step=1)
                new_hours = st.number_input("Hours Studied", min_value=0, max_value=100, value=20, step=1)
                new_attendance = st.number_input("Attendance (%)", min_value=0, max_value=100, value=85, step=1)
            with c2:
                new_score = st.number_input("Exam Score", min_value=0, max_value=120, value=75, step=1)
                new_parental = st.selectbox("Parental Involvement", ["Low", "Medium", "High"], index=1)
                new_resources = st.selectbox("Access to Resources", ["Low", "Medium", "High"], index=1)
                new_motivation = st.selectbox("Motivation Level", ["Low", "Medium", "High"], index=1)

            create_submitted = st.form_submit_button("Add Student")

        if create_submitted:
            new_id = insert_student(
                new_gender,
                int(new_age),
                int(new_hours),
                int(new_attendance),
                int(new_score),
                new_parental,
                new_resources,
                new_motivation,
            )
            st.success(f"Student added successfully with Student_ID = {new_id}!")
            st.dataframe(fetch_student_by_id(new_id), width="stretch", hide_index=True)

    # --- UPDATE ---
    with tab_update:
        st.subheader("Update Student Record by Student ID")
        upd_id = st.number_input("Student ID to Update", min_value=1, step=1, key="upd_id")
        existing_df = fetch_student_by_id(int(upd_id))

        if existing_df.empty:
            st.warning(f"No student found with Student_ID = {int(upd_id)}.")
        else:
            row = existing_df.iloc[0]
            st.write("**Current Details:**")
            st.dataframe(existing_df, width="stretch", hide_index=True)

            gender_list = ["Male", "Female"]
            level_list = ["Low", "Medium", "High"]

            default_gender_idx = gender_list.index(row["Gender"]) if row["Gender"] in gender_list else 0
            default_age = int(row["Age"]) if pd.notnull(row["Age"]) else 20
            default_parental_idx = (
                level_list.index(row["Parental_Involvement"])
                if row["Parental_Involvement"] in level_list
                else 1
            )
            default_resource_idx = (
                level_list.index(row["Access_to_Resources"])
                if row["Access_to_Resources"] in level_list
                else 1
            )
            default_motivation_idx = (
                level_list.index(row["Motivation_Level"])
                if row["Motivation_Level"] in level_list
                else 1
            )

            with st.form(f"update_student_form_{int(upd_id)}"):
                u1, u2 = st.columns(2)
                with u1:
                    upd_gender = st.selectbox(
                        "Gender",
                        gender_list,
                        index=default_gender_idx,
                        key=f"upd_gender_{int(upd_id)}",
                    )
                    upd_age = st.number_input(
                        "Age",
                        min_value=10,
                        max_value=60,
                        value=default_age,
                        step=1,
                        key=f"upd_age_{int(upd_id)}",
                    )
                    upd_hours = st.number_input(
                        "Hours Studied",
                        min_value=0,
                        max_value=100,
                        value=int(row["Hours_Studied"]),
                        step=1,
                        key=f"upd_hours_{int(upd_id)}",
                    )
                    upd_attendance = st.number_input(
                        "Attendance (%)",
                        min_value=0,
                        max_value=100,
                        value=int(row["Attendance"]),
                        step=1,
                        key=f"upd_att_{int(upd_id)}",
                    )
                with u2:
                    upd_score = st.number_input(
                        "Exam Score",
                        min_value=0,
                        max_value=120,
                        value=int(row["Exam_Score"]),
                        step=1,
                        key=f"upd_score_{int(upd_id)}",
                    )
                    upd_parental = st.selectbox(
                        "Parental Involvement",
                        level_list,
                        index=default_parental_idx,
                        key=f"upd_par_{int(upd_id)}",
                    )
                    upd_resources = st.selectbox(
                        "Access to Resources",
                        level_list,
                        index=default_resource_idx,
                        key=f"upd_res_{int(upd_id)}",
                    )
                    upd_motivation = st.selectbox(
                        "Motivation Level",
                        level_list,
                        index=default_motivation_idx,
                        key=f"upd_mot_{int(upd_id)}",
                    )

                update_submitted = st.form_submit_button("Update Student")

            if update_submitted:
                update_student(
                    int(upd_id),
                    upd_gender,
                    int(upd_age),
                    int(upd_hours),
                    int(upd_attendance),
                    int(upd_score),
                    upd_parental,
                    upd_resources,
                    upd_motivation,
                )
                st.success(f"Student_ID = {int(upd_id)} updated successfully!")
                st.dataframe(fetch_student_by_id(int(upd_id)), width="stretch", hide_index=True)

    # --- DELETE ---
    with tab_delete:
        st.subheader("Delete Student Record by Student ID")
        del_id = st.number_input("Student ID to Delete", min_value=1, step=1, key="del_id")
        del_preview = fetch_student_by_id(int(del_id))

        if del_preview.empty:
            st.warning(f"No student found with Student_ID = {int(del_id)}.")
        else:
            st.write("**Record to be Deleted:**")
            st.dataframe(del_preview, width="stretch", hide_index=True)
            if st.button("Delete Student", type="primary"):
                deleted = delete_student(int(del_id))
                if deleted > 0:
                    st.success(f"Student_ID = {int(del_id)} deleted successfully.")
                    st.write("**Updated Student Records (Latest 10):**")
                    st.dataframe(fetch_all_students().head(10), width="stretch", hide_index=True)
                else:
                    st.error("Deletion failed. Record not found.")

    # Populate Read & Search table after any Create/Update/Delete in the same rerun
    db_df = fetch_all_students()
    records_count_placeholder.write(f"**Total Records in Database:** {len(db_df)}")
    records_table_placeholder.dataframe(db_df, width="stretch", hide_index=True)
