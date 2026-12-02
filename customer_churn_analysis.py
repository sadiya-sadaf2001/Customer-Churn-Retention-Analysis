import openpyxl

print(openpyxl.__version__)


# ==========================================
# PROJECT 3: CUSTOMER CHURN & RETENTION ANALYSIS
# ==========================================

# Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import openpyxl

from pathlib import Path

print("All libraries imported successfully!")

# ==========================================
# LOAD THE DATASET
# ==========================================

# Get the location of our current Python file
project_path = Path(__file__).resolve().parent

# Locate the dataset folder
dataset_path = project_path / "dataset"

# Specify the CSV file
file_path = dataset_path / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# Read the CSV file
df = pd.read_csv(file_path)

print("\nDataset loaded successfully!")

# Display first five rows

print("\nFirst 5 rows:")
print(df.head())

# Display dataset information

print("\nDataset Information:")
df.info()

# Statistical summary

print("\nStatistical Summary:")
print(df.describe(include="all")) 


# ==========================================
# STEP 2: INITIAL DATA QUALITY INSPECTION
# ==========================================

# 1. Check dataset dimensions
print("\nDataset dimensions:")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 2. Check column names
print("\nColumn names:")
print(df.columns.tolist())

# 3. Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# 4. Check duplicate records
print("\nTotal duplicate rows:")
print(df.duplicated().sum())

# 5. Check data types
print("\nData types:")
print(df.dtypes)

# 6. Check blank values in TotalCharges
print("\nBlank TotalCharges:")
print((df["TotalCharges"].str.strip() == "").sum())

# 7. Check churn distribution
print("\nChurn distribution:")
print(df["Churn"].value_counts())



# ==========================================
# STEP 3: INVESTIGATE BLANK TOTAL CHARGES
# ==========================================

# Display customer records where TotalCharges is blank

blank_records = df[df["TotalCharges"].str.strip() == ""]

print("\nCustomers with blank TotalCharges:")
print(blank_records[["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]])

# Check how many customers have zero tenure

print("\nCustomers with zero tenure:")
print((df["tenure"] == 0).sum())


# ==========================================
# STEP 4: DATA CLEANING
# ==========================================

# Create a copy of the original dataset
df_clean = df.copy()

# Convert blank spaces in TotalCharges to missing values
df_clean["TotalCharges"] = df_clean["TotalCharges"].str.strip()

df_clean["TotalCharges"] = df_clean["TotalCharges"].replace("", np.nan)

# Convert TotalCharges from string to numeric
df_clean["TotalCharges"] = pd.to_numeric(
    df_clean["TotalCharges"],
    errors="coerce"
)

# Fill missing TotalCharges with 0 for zero-tenure customers
df_clean.loc[
    (df_clean["tenure"] == 0) & (df_clean["TotalCharges"].isna()),
    "TotalCharges"
] = 0

# ==========================================
# VALIDATE THE CLEANED DATA
# ==========================================

print("\nData cleaning completed!")

print("\nTotalCharges data type:")
print(df_clean["TotalCharges"].dtype)

print("\nRemaining missing values in TotalCharges:")
print(df_clean["TotalCharges"].isnull().sum())

print("\nNumber of customer records after cleaning:")
print(df_clean.shape)

print("\nZero-tenure customer records after cleaning:")
print(df_clean.loc[
    df_clean["tenure"] == 0,
    ["customerID", "tenure", "TotalCharges"]
])


# ==========================================
# STEP 5: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

# 1. Count customers in each churn category
churn_counts = df_clean["Churn"].value_counts()

print("\nCustomer Churn Count:")
print(churn_counts)

# 2. Calculate the overall churn rate
churn_rate = df_clean["Churn"].eq("Yes").mean() * 100

print("\nOverall Churn Rate:")
print(round(churn_rate, 2), "%")

# 3. Calculate the number of customers who stayed
retained_customers = df_clean["Churn"].eq("No").sum()

print("\nCustomers Retained:")
print(retained_customers)

# 4. Calculate the number of customers who left
churned_customers = df_clean["Churn"].eq("Yes").sum()

print("\nCustomers Churned:")
print(churned_customers)


# ==========================================
# STEP 6: CHURN BY CONTRACT TYPE
# ==========================================

contract_churn = df_clean.groupby("Contract")["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
)

print("\nChurn Rate by Contract Type:")
print(contract_churn.round(2))



# ==========================================
# STEP 7: CHURN BY TENURE
# ==========================================

# Create tenure groups
df_clean["TenureGroup"] = pd.cut(
    df_clean["tenure"],
    bins=[-1, 12, 24, 48, 60, 72],
    labels=["0-12 Months", "13-24 Months",
            "25-48 Months", "49-60 Months", "61-72 Months"]
)

# Calculate churn rate for each tenure group
tenure_churn = df_clean.groupby(
    "TenureGroup", observed=False
)["Churn"].apply(lambda x: (x == "Yes").mean() * 100)

print("\nChurn Rate by Tenure Group:")
print(tenure_churn.round(2))



# ==========================================
# STEP 8: CHURN BY MONTHLY CHARGES
# ==========================================

monthly_charges_churn = df_clean.groupby("Churn")[
    "MonthlyCharges"
].mean()

print("\nAverage Monthly Charges by Churn:")
print(monthly_charges_churn.round(2))


# ==========================================
# STEP 9: CHURN BY PAYMENT METHOD
# ==========================================

payment_churn = df_clean.groupby("PaymentMethod")["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
)

print("\nChurn Rate by Payment Method:")
print(payment_churn.round(2))


# ==========================================
# STEP 10: DATA VISUALIZATION
# ==========================================

# Chart 1: Churn Rate by Contract Type

plt.figure(figsize=(8, 5))

sns.barplot(
    x=contract_churn.index,
    y=contract_churn.values
)

plt.title("Customer Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")

plt.tight_layout()

plt.savefig(
    project_path / "charts" / "churn_by_contract.png",
    dpi=300
)

plt.show()



# Chart 2: Churn Rate by Tenure Group

plt.figure(figsize=(9, 5))

sns.barplot(
    x=tenure_churn.index,
    y=tenure_churn.values
)

plt.title("Customer Churn Rate by Tenure Group")
plt.xlabel("Customer Tenure")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    project_path / "charts" / "churn_by_tenure.png",
    dpi=300
)

plt.show()


# Chart 3: Average Monthly Charges by Churn

plt.figure(figsize=(7, 5))

sns.barplot(
    x=monthly_charges_churn.index,
    y=monthly_charges_churn.values
)

plt.title("Average Monthly Charges by Churn")
plt.xlabel("Customer Churn")
plt.ylabel("Average Monthly Charges")
plt.tight_layout()

plt.savefig(
    project_path / "charts" / "monthly_charges_by_churn.png",
    dpi=300
)

plt.show()


# Chart 4: Churn Rate by Payment Method

plt.figure(figsize=(10, 5))

sns.barplot(
    x=payment_churn.index,
    y=payment_churn.values
)

plt.title("Customer Churn Rate by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    project_path / "charts" / "churn_by_payment_method.png",
    dpi=300
)

plt.show()




# ==========================================
# STEP 12: PREPARE EXCEL REPORT DATA
# ==========================================

# 1. Overall churn summary
churn_summary = df_clean["Churn"].value_counts().rename_axis(
    "Churn Status"
).reset_index(name="Customer Count")

churn_summary["Percentage (%)"] = (
    churn_summary["Customer Count"] / len(df_clean) * 100
).round(2)


# 2. Contract analysis
contract_report = contract_churn.rename(
    "Churn Rate (%)"
).reset_index()


# 3. Tenure analysis
tenure_report = tenure_churn.rename(
    "Churn Rate (%)"
).reset_index()


# 4. Monthly charges analysis
monthly_report = monthly_charges_churn.rename(
    "Average Monthly Charges"
).reset_index()


# 5. Payment method analysis
payment_report = payment_churn.rename(
    "Churn Rate (%)"
).reset_index()


# 6. Business insights
business_insights = pd.DataFrame({
    "Analysis": [
        "Overall Churn",
        "Contract Analysis",
        "Tenure Analysis",
        "Monthly Charges",
        "Payment Method"
    ],
    "Finding": [
        "26.54% of customers have churned.",
        "Month-to-month customers have the highest churn rate at 42.71%.",
        "Customers with 0-12 months tenure have the highest churn rate at 47.44%.",
        "Churned customers pay an average of 74.44 per month compared with 61.27 for retained customers.",
        "Electronic check users have the highest churn rate at 45.29%."
    ],
    "Recommendation": [
        "Investigate customer reasons for leaving and improve retention.",
        "Explore suitable long-term contract incentives.",
        "Improve onboarding and support for new customers.",
        "Review pricing and perceived service value.",
        "Investigate the electronic check billing experience."
    ]
})

print("\nExcel report tables prepared successfully!")



# ==========================================
# STEP 13: CREATE AUTOMATED EXCEL WORKBOOK
# ==========================================

report_path = project_path / "reports" / "Customer_Churn_Analysis_Report.xlsx"

with pd.ExcelWriter(report_path, engine="openpyxl") as writer:

    df_clean.to_excel(
        writer, sheet_name="Customer Data", index=False
    )

    churn_summary.to_excel(
        writer, sheet_name="Churn Summary", index=False
    )

    contract_report.to_excel(
        writer, sheet_name="Contract Analysis", index=False
    )

    tenure_report.to_excel(
        writer, sheet_name="Tenure Analysis", index=False
    )

    monthly_report.to_excel(
        writer, sheet_name="Monthly Charges", index=False
    )

    payment_report.to_excel(
        writer, sheet_name="Payment Analysis", index=False
    )

    business_insights.to_excel(
        writer, sheet_name="Business Insights", index=False
    )

print("\nExcel report generated successfully!")
print("Report location:", report_path)




# ==========================================
# STEP 14: FORMAT EXCEL REPORT
# ==========================================

from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.drawing.image import Image as ExcelImage
from openpyxl.utils import get_column_letter

# Open the generated workbook
workbook = openpyxl.load_workbook(report_path)

# Format every worksheet
for worksheet in workbook.worksheets:

    # Style header row
    for cell in worksheet[1]:
        cell.font = Font(
            bold=True,
            color="FFFFFF",
            size=11
        )

        cell.fill = PatternFill(
            start_color="1F4E78",
            end_color="1F4E78",
            fill_type="solid"
        )

        cell.alignment = Alignment(
            horizontal="center",
            vertical="center"
        )

    # Adjust column widths
    for column in worksheet.columns:
        max_length = 0
        column_letter = get_column_letter(column[0].column)

        for cell in column:
            if cell.value is not None:
                max_length = max(
                    max_length,
                    len(str(cell.value))
                )

        worksheet.column_dimensions[column_letter].width = min(
            max_length + 4, 55
        )

    # Freeze header row
    worksheet.freeze_panes = "A2"

    # Enable filters
    worksheet.auto_filter.ref = worksheet.dimensions


# ==========================================
# STEP 15: INSERT CHARTS INTO EXCEL
# ==========================================

chart_locations = {
    "Contract Analysis": [
        ("churn_by_contract.png", "D2")
    ],

    "Tenure Analysis": [
        ("churn_by_tenure.png", "D2")
    ],

    "Monthly Charges": [
        ("monthly_charges_by_churn.png", "D2")
    ],

    "Payment Analysis": [
        ("churn_by_payment_method.png", "D2")
    ]
}

for sheet_name, charts in chart_locations.items():

    worksheet = workbook[sheet_name]

    for chart_file, position in charts:

        chart_path = project_path / "charts" / chart_file

        chart_image = ExcelImage(str(chart_path))

        chart_image.width = 600
        chart_image.height = 350

        worksheet.add_image(chart_image, position)


# ==========================================
# STEP 16: SAVE FINAL EXCEL REPORT
# ==========================================

workbook.save(report_path)

print("\nProfessional Excel report created successfully!")
print("Charts inserted successfully!")
print("Final report saved at:", report_path)

