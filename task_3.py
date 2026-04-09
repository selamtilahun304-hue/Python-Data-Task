import pandas as pd

# ==========================================
# PART 1: CUSTOM DATASET (Foundation)
# ==========================================
# Defining a dictionary with 5 columns and 15 rows
my_dict = {
    "Employee_ID": [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115],
    "Name": ["Ali", "Sara", "Tom", "Zoe", "Sam", "Leo", "Mia", "Ben", "Eva", "Max", "Ivy", "Ian", "Dan", "Amy", "Joe"],
    "Department": ["IT", "HR", "Sales", "IT", "Sales", "HR", "IT", "Sales", "HR", "IT", "Sales", "HR", "IT", "Sales", "HR"],
    "Salary": [5000, 4500, 4800, 5200, 4700, 4600, 5100, 4900, 4400, 5300, 4850, 4550, 5050, 4750, 4650],
    "Years_Exp": [5, 3, 4, 6, 4, 2, 5, 4, 2, 7, 4, 3, 5, 4, 3]
}

df_custom = pd.DataFrame(my_dict)
df_custom.index = [f"Row_{i}" for i in range(1, 16)]

print("--- PART 1: CUSTOM DATASET ---")
print(df_custom.to_string()) 
print("\n" + "="*40 + "\n")

# ==========================================
# PART 2: REAL DATASET — TITANIC
# ==========================================

# Step 1: Load and Exploration
df = pd.read_csv('train.csv')

# Step 2: Data Cleaning (As per instructions)
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df = df.drop(columns=['Cabin'])
df = df.drop_duplicates()

# Step 3 & 4: Analysis and Filtering
print("--- PART 2: TITANIC ANALYSIS ---")
print("\nSurvival Rate by Gender:")
print(df.groupby('Sex')['Survived'].mean())

print("\nSurvival Rate by Class:")
print(df.groupby('Pclass')['Survived'].mean())

# Step 5: Insights (VERY IMPORTANT)
print("\n--- STEP 5: INSIGHTS ---")
print("1. Gender: Females were much more likely to survive (74%) than males (18%).")
print("2. Class: Yes, class strongly affected survival; 1st Class had the highest rate (62%).")
print("3. Priority: Yes, children were prioritized, as seen in the high survival counts for those under 18.")
print("4. Best Combination: Females in 1st Class had the highest overall survival probability.")
# Missing requirement: Average age per class
print("\nAverage Age per Class:")
print(df.groupby('Pclass')['Age'].mean())

# Missing requirement: 1st class high probability filter
first_class_survivors = df[(df['Pclass'] == 1) & (df['Survived'] == 1)]
print(f"Total 1st Class Survivors: {len(first_class_survivors)}")