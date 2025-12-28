import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="DataTalk- Conversational Data Analysis",
    layout= "wide"
)

st.title("DataTalk")
st.subheader("Conversational Data Analysis & Auto-Visualization System")
st.markdown("Upload your dataset and instantly explore insights using **Interactive Analysis**.")

st.sidebar.header("Upload your dataset")

uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel file",
                                        type=["csv","xlsx"])

def load_data(file):
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)
    return df

if uploaded_file is not None:
    df = load_data(uploaded_file)

    st.success("Dataset is Uploaded sucessfully!")

    st.header("Dataset")
    st.dataframe(df.head())

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())

    st.header("Column Information")
    col_info = pd.DataFrame({
    "Column Name": df.columns,
    "Data Types": df.dtypes.astype(str),
    "Missing Values": df.isnull().sum().values
    })

    st.dataframe(col_info)

else:
    st.info("Please upload a dataset to get started.")

def load_data(file):
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)
    return df

def clean_column_names(df):
    df.columns = (
        df.columns
        .str.lower()
        .str.strip()
        .str.replace(" ", "_")
    )
    return df

def handle_missing_values(df):
    for col in df.columns:
        if df[col].dtype in ["int64", "float64"]:
            df[col].fillna(df[col].mean(), inplace=True)
        else:
            df[col].fillna(df[col].mode()[0], inplace=True)
    return df

def detect_outliers(df):
    outlier_report = {}
    numeric_cols = df.select_dtypes(include=np.number).columns

    for col in numeric_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        outlier_report[col] = outliers.shape[0]

    return outlier_report

def detect_date_columns(df):
    date_cols = []
    for col in df.columns:
        try:
            pd.to_datetime(df[col])
            date_cols.append(col)
        except:
            pass
    return date_cols


if uploaded_file is not None:
    df = load_data(uploaded_file)

    st.success("Dataset uploaded successfully!")
    df = clean_column_names(df)
    st.header("Dataset Preview")
    st.dataframe(df.head())

    st.header("Missing Values Report")
    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values
    })
    st.dataframe(missing_df)

if st.checkbox("Fix missing values automatically"):
        df = handle_missing_values(df)
        st.success("Missing values handled successfully!")

        st.header("Outlier Detection (IQR Method)")
        outliers = detect_outliers(df)
        outlier_df = pd.DataFrame.from_dict(
            outliers, orient="index", columns=["Outlier Count"]
        )
        st.dataframe(outlier_df)

        st.header("Auto Detected Date Columns")
        date_cols = detect_date_columns(df)

        if date_cols:
            st.write(date_cols)
        else:
            st.info("No date columns detected.")
else:
    st.info("Please upload a dataset to get started.")

if uploaded_file is not None:
    df = load_data(uploaded_file)
    df = clean_column_names(df)

    st.success("Dataset uploaded successfully!")
    st.header("Dataset Overview")
    st.dataframe(df.head())
    st.header("Summary Statistics")
    st.dataframe(df.describe())
    st.header("Missing Values Report")
    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values
    })
    st.dataframe(missing_df)
    st.header("Numerical Feature Analysis")
    num_cols = df.select_dtypes(include=np.number).columns
    if len(num_cols) > 0:
        selected_num = st.selectbox(
            "Select numerical column",
            num_cols
        )

        fig, ax = plt.subplots()
        sns.histplot(df[selected_num], kde=True, ax=ax)
        ax.set_title(f"Distribution of {selected_num}")
        st.pyplot(fig)

    else:
        st.info("No numerical columns found.")
    st.header("Categorical Feature Analysis")
    cat_cols = df.select_dtypes(include="object").columns

    if len(cat_cols) > 0:
        selected_cat = st.selectbox(
            "Select categorical column",
            cat_cols
        )

        value_counts = df[selected_cat].value_counts().head(10)

        fig, ax = plt.subplots()
        value_counts.plot(kind="bar", ax=ax)
        ax.set_title(f"Top Categories in {selected_cat}")
        st.pyplot(fig)

    else:
        st.info("No categorical columns found.")

    st.header("Correlation Heatmap")
    if len(num_cols) > 1:
        corr = df[num_cols].corr()

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)
    else:
        st.info("Not enough numerical columns for correlation.")

else:
    st.info("Please upload a dataset to get started.")

if uploaded_file is not None:
    df = load_data(uploaded_file)
    df = clean_column_names(df)

    st.success("Dataset uploaded successfully!")
    st.dataframe(df.head())

    st.header("Chat With Your Data")

    user_question = st.text_input(
        "Ask a question about your dataset",
        placeholder="e.g. average sales, max profit, sales trend"
    )

    if user_question:
        question = user_question.lower()
        columns = df.columns.tolist()

        if "average" in question or "mean" in question:
            col = detect_column_from_question(question, columns)
            if col:
                result = df[col].mean()
                st.success(f"Average of `{col}` is **{result:.2f}**")

                fig, ax = plt.subplots()
                ax.bar([col], [result])
                ax.set_title(f"Average of {col}")
                st.pyplot(fig)
            else:
                st.error("Column not detected.")
        elif "max" in question or "highest" in question:
            col = detect_column_from_question(question, columns)
            if col:
                result = df[col].max()
                st.success(f"Maximum `{col}` value is **{result}**")
            else:
                st.error("Column not detected.")
        elif "min" in question or "lowest" in question:
            col = detect_column_from_question(question, columns)
            if col:
                result = df[col].min()
                st.success(f"Minimum `{col}` value is **{result}**")
            else:
                st.error("Column not detected.")

        elif "trend" in question or "over time" in question:
            num_cols = df.select_dtypes(include=np.number).columns
            date_cols = df.select_dtypes(include=["datetime", "object"]).columns

            if len(num_cols) > 0 and len(date_cols) > 0:
                x = date_cols[0]
                y = num_cols[0]

                fig, ax = plt.subplots()
                ax.plot(df[y])
                ax.set_title(f"{y} Trend")
                ax.set_xlabel("Index")
                ax.set_ylabel(y)
                st.pyplot(fig)
                st.success("Trend chart generated")
            else:
                st.error("Not enough data for trend analysis.")

        elif "count" in question:
            st.success(f"Total rows in dataset: **{df.shape[0]}**")

        else:
            st.warning("Question not understood. Try: average, max, min, trend")

    else:
        st.info("Please upload a dataset to begin.")

def load_data(file):
    if file.name.endswith(".csv"):
        return pd.read_csv(file)
    else:
        return pd.read_excel(file)

def clean_column_names(df):
    df.columns = (
        df.columns.str.lower()
        .str.strip()
        .str.replace(" ", "_")
    )
    return df

def auto_chart(df, x, y):
    if df[x].dtype == "object" and np.issubdtype(df[y].dtype, np.number):
        chart_type = "bar"
    elif np.issubdtype(df[x].dtype, np.number) and np.issubdtype(df[y].dtype, np.number):
        chart_type = "scatter"
    else:
        chart_type = "line"
    return chart_type

if uploaded_file is not None:
    df = load_data(uploaded_file)
    df = clean_column_names(df)

    st.success("Dataset uploaded successfully!")
    st.dataframe(df.head())

    st.divider()
    st.header("Auto Visualization")

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    all_cols = df.columns.tolist()

    if len(num_cols) >= 1:
        x_axis = st.selectbox("Select X-axis", all_cols)
        y_axis = st.selectbox("Select Y-axis (numeric)", num_cols)

        chart = auto_chart(df, x_axis, y_axis)

        fig, ax = plt.subplots()

        if chart == "bar":
            df.groupby(x_axis)[y_axis].mean().plot(kind="bar", ax=ax)
            ax.set_title(f"Bar Chart: {y_axis} by {x_axis}")

        elif chart == "scatter":
            ax.scatter(df[x_axis], df[y_axis])
            ax.set_title(f"Scatter Plot: {x_axis} vs {y_axis}")

        else:
            ax.plot(df[y_axis])
            ax.set_title(f"Line Chart: {y_axis}")

        st.pyplot(fig)
        st.success(f"Auto-selected chart type: **{chart.upper()}**")

    else:
        st.warning("Not enough numeric columns for visualization.")

    st.divider()

    st.header("Manual Chart Builder")

    chart_type = st.selectbox(
        "Choose Chart Type",
        ["Bar", "Line", "Scatter", "Histogram", "Boxplot"]
    )

    col1, col2 = st.columns(2)

    with col1:
        x_col = st.selectbox("X-Axis", all_cols)

    with col2:
        y_col = st.selectbox("Y-Axis", num_cols)

    fig, ax = plt.subplots()

    if chart_type == "Bar":
        df.groupby(x_col)[y_col].mean().plot(kind="bar", ax=ax)

    elif chart_type == "Line":
        ax.plot(df[y_col])

    elif chart_type == "Scatter":
        ax.scatter(df[x_col], df[y_col])

    elif chart_type == "Histogram":
        ax.hist(df[y_col], bins=20)

    elif chart_type == "Boxplot":
        ax.boxplot(df[y_col])

    ax.set_title(f"{chart_type} Chart")
    st.pyplot(fig)

else:
    st.info("Please upload a dataset to begin.")

st.sidebar.title("📌 DataTalk Menu")
page = st.sidebar.radio(
    "Navigate",
    ["Home", "Upload", "EDA", "Chat", "Visualize", "About"]
)

def load_data(file):
    if file.name.endswith(".csv"):
        return pd.read_csv(file)
    return pd.read_excel(file)

def clean_cols(df):
    df.columns = df.columns.str.lower().str.strip().str.replace(" ", "_")
    return df

if page == "Home":
    st.title("DataTalk")
    st.write("""
    **DataTalk** is a conversational data analysis system that allows users to:
    - Upload datasets
    - Perform automated EDA
    - Ask questions in natural language
    - Generate smart visualizations
    """)

elif page == "Upload":
    file = st.file_uploader("Upload CSV or Excel", ["csv", "xlsx"])
    if file:
        df = clean_cols(load_data(file))
        st.success("Dataset loaded")
        st.dataframe(df.head())
        st.write("Shape:", df.shape)

elif page == "EDA":
    file = st.file_uploader("Upload dataset", ["csv", "xlsx"])
    if file:
        df = clean_cols(load_data(file))
        st.subheader("Summary Statistics")
        st.dataframe(df.describe())

        st.subheader("Missing Values")
        st.dataframe(df.isnull().sum())

elif page == "Chat":
    file = st.file_uploader("Upload dataset", ["csv", "xlsx"])
    if file:
        df = clean_cols(load_data(file))
        q = st.text_input("Ask a question (e.g. average sales)")
        if q:
            q = q.lower()
            for col in df.columns:
                if col in q and "average" in q:
                    st.success(f"Average {col}: {df[col].mean():.2f}")

elif page == "Visualize":
    file = st.file_uploader("Upload dataset", ["csv", "xlsx"])
    if file:
        df = clean_cols(load_data(file))
        num_cols = df.select_dtypes(include=np.number).columns
        x = st.selectbox("X-axis", df.columns)
        y = st.selectbox("Y-axis", num_cols)

        fig, ax = plt.subplots()
        ax.scatter(df[x], df[y])
        ax.set_title(f"{x} vs {y}")
        st.pyplot(fig)

elif page == "About":
    st.subheader("👩‍💻 About the Creator")
    st.write("""
    **Name:** Mehakpreet Kaur  
    **Degree:** B.Tech CSE  
    **Project:** DataTalk – Conversational Data Analysis  

    **Skills Used:**  
    Python, Pandas, Streamlit, Data Analysis, Visualization, NLP logic
    """)
