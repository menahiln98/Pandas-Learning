# The Scenario:
# You're a data analyst at a company. You have an employee dataset. Your manager wants a complete report covering performance, salary analysis, department insights, and flagging problems.

# Step 1: Create & Load Data:

import pandas as pd
import numpy as np

# Simulating a CSV file
data = {
    "EmpID":      list(range(1, 21)),
    "Name":       ["Amna", "Bahram", "Cahil", "Danish", "Elnaz",
                   "Farhad", "Ghazaleh", "Haider", "Iram", "Jahan",
                   "Kaveh", "Layl", "Mahnaz", "Nava", "Omed",
                   "Peyman", "Qirat", "Rudaba", "Sameer", "Tabana"],

    "Department": ["HR", "IT", "Finance", "IT", "HR",
                   "Finance", "IT", "HR", "Finance", "IT",
                   "HR", "IT", "Finance", "IT", "HR",
                   "Finance", "IT", "HR", "Finance", "IT"],

    "City":       ["Lahore", "Karachi", "Lahore", "Islamabad", "Karachi",
                   "Lahore", "Islamabad", "Karachi", "Lahore", "Islamabad",
                   "Karachi", "Lahore", "Islamabad", "Karachi", "Lahore",
                   "Islamabad", "Karachi", "Lahore", "Islamabad", "Karachi"],

    "Salary":     [50000, 80000, 65000, 90000, 72000,
                   60000, 95000, 48000, 70000, 85000,
                   55000, 92000, 67000, 88000, 52000,
                   63000, 91000, 49000, 74000, 86000],

    "Experience": [3, 8, 5, 12, 4, 6, 10, 2, 7, 9,
                   4, 11, 6, 9, 3, 5, 10, 2, 8, 9],

    "Score":      [85, 90, 78, 95, 88, 70, 92, 65, 80, 91,
                   83, 94, 76, 89, 72, 68, 93, 60, 82, 87],

    "Age":        [28, 35, 32, 45, 29, 38, 42, 26, 36, 40,
                   30, 44, 34, 41, 27, 33, 43, 25, 37, 39]
}

# Introduce some missing values (realistic)
data["Salary"][4]  = np.nan
data["Score"][7]   = np.nan
data["Score"][14]  = np.nan
data["Experience"][2] = np.nan

df = pd.DataFrame(data)

#Save and reload (simulating real CSV workflow)
df.to_csv("employees.csv", index=False)
df = pd.read_csv("employees.csv")

print("Data loaded successfully!")
print(f"Shape: {df.shape}")

# Step 2: Data Exploration:

print("=== BASIC INFO ===")
print(df.info())

print("\n=== FIRST 5 ROWS ===")
print(df.head())

print("\n=== STATISTICS ===")
print(df.describe().round(1))

print("\n=== MISSING VALUES ===")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(1)
missing_report = pd.DataFrame({
    "Missing Count": missing,
    "Missing %": missing_pct
})
print(missing_report[missing_report["Missing Count"] > 0])

# Step 3: Clean the Data:

print("=== CLEANING DATA ===")

# Fix missing salary with department median
df["Salary"] = df.groupby("Department")["Salary"].transform(
    lambda x: x.fillna(x.median())
)

# Fix missing score with overall median
df["Score"] = df["Score"].fillna(df["Score"].median())

# Fix missing experience with median
df["Experience"] = df["Experience"].fillna(df["Experience"].median())

print("Missing values after cleaning:")
print(df.isnull().sum())
# All zeros        

# Step 4: Feature Engineering:

print("=== ADDING NEW FEATURES ===")

# Monthly salary
df["Monthly_Salary"] = (df["Salary"] / 12).round(0)

# Performance grade
conditions = [
    df["Score"] >= 90,
    df["Score"] >= 80,
    df["Score"] >= 70,
]
choices = ["A", "B", "C"]
df["Grade"] = np.select(conditions, choices, default="D")

# Seniority level
def seniority(exp):
    if exp <= 3:
        return "Junior"
    elif exp <= 7:
        return "Mid"
    else:
        return "Senior"

df["Level"] = df["Experience"].apply(seniority)

# Bonus (IT gets 15%, others 10%)
df["Bonus"] = np.where(
    df["Department"] == "IT",
    df["Salary"] * 0.15,
    df["Salary"] * 0.10
).round(0)

# Total compensation
df["Total_Comp"] = df["Salary"] + df["Bonus"]

# Flag underpaid (below department average)
df["Dept_Avg_Salary"] = df.groupby("Department")["Salary"].transform("mean")
df["Underpaid"] = df["Salary"] < df["Dept_Avg_Salary"]

print(df[["Name", "Grade", "Level", "Bonus", "Underpaid"]].head(10))

# Step 5: Analysis & Insights:

print("\n" + "="*50)
print("     COMPANY ANALYSIS REPORT")
print("="*50)

# Department summary
print("\n--- DEPARTMENT SUMMARY ---")
dept_report = df.groupby("Department").agg(
    Headcount    = ("Name",       "count"),
    Avg_Salary   = ("Salary",     "mean"),
    Max_Salary   = ("Salary",     "max"),
    Avg_Score    = ("Score",      "mean"),
    Avg_Exp      = ("Experience", "mean"),
    Total_Cost   = ("Total_Comp", "sum")
).round(1).reset_index()
print(dept_report)

# City summary
print("\n--- CITY SUMMARY ---")
city_report = df.groupby("City").agg(
    Headcount  = ("Name",   "count"),
    Avg_Salary = ("Salary", "mean"),
    Avg_Score  = ("Score",  "mean")
).round(1).reset_index()
print(city_report)

# Grade distribution
print("\n--- GRADE DISTRIBUTION ---")
grade_dist = df["Grade"].value_counts().reset_index()
grade_dist.columns = ["Grade", "Count"]
print(grade_dist)

# Level distribution
print("\n--- SENIORITY LEVELS ---")
print(df["Level"].value_counts())

# Top 5 performers
print("\n--- TOP 5 PERFORMERS ---")
top5 = df.nlargest(5, "Score")[["Name", "Department", "Score",
                                  "Grade", "Salary"]]
print(top5)

# Bottom 5 performers
print("\n--- NEEDS IMPROVEMENT ---")
bottom5 = df.nsmallest(5, "Score")[["Name", "Department",
                                      "Score", "Grade", "Salary"]]
print(bottom5)

# Underpaid employees
print("\n--- UNDERPAID EMPLOYEES ---")
underpaid = df[df["Underpaid"] == True][["Name", "Department",
                                           "Salary", "Dept_Avg_Salary"]]
underpaid["Difference"] = (underpaid["Dept_Avg_Salary"]
                          - underpaid["Salary"]).round(0)
print(underpaid.sort_values("Difference", ascending=False))

# Salary outliers (above 2 std)
print("\n--- HIGH SALARY OUTLIERS ---")
mean_sal = df["Salary"].mean()
std_sal  = df["Salary"].std()
outliers = df[df["Salary"] > mean_sal + 2 * std_sal]
print(outliers[["Name", "Department", "Salary"]]
      if len(outliers) > 0 else "No outliers found")

# Step 6: Save Final Report:

# Save clean analyzed data
df.to_csv("employee_report.csv", index=False)
print("\nReport saved to employee_report.csv")

# Save department summary separately
dept_report.to_csv("dept_summary.csv", index=False)
print("Department summary saved to dept_summary.csv")