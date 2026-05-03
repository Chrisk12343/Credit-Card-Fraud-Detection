# ==============================
# IMPORTS
# ==============================

# pandas is used to load and work with the dataset (like a spreadsheet)
import pandas as pd

# Splits dataset into training and testing portions
from sklearn.model_selection import train_test_split

# Decision Tree model (REQUIRED for your assignment)
from sklearn.tree import DecisionTreeClassifier

# Used to measure how accurate the model is
from sklearn.metrics import accuracy_score, confusion_matrix


# ==============================
# INTRO (USER EXPERIENCE)
# ==============================

# Program title
print("💳 CREDIT CARD FRAUD DETECTOR 💳")

# Formatting line for cleaner output
print("====================================")

# Explain what the AI does
print("Predicts if a transaction is FRAUD or NOT FRAUD")

# Closing line
print("====================================\n")


# ==============================
# LOAD DATA
# ==============================

# Load dataset from CSV file
# IMPORTANT: file must be in the same folder as this script
data = pd.read_csv("creditcard.csv")


# ==============================
# FEATURES + TARGET
# ==============================

# Features (X) = input data used to make predictions
# We are using:
# - Time → seconds since first transaction
# - Amount → transaction value in dollars
X = data[["Time", "Amount"]]

# Target (y) = what we want to predict
# 0 = Not Fraud, 1 = Fraud
y = data["Class"]


# ==============================
# SPLIT DATA
# ==============================

# Split dataset into:
# - 80% training data → used to teach the model
# - 20% testing data → used to evaluate performance
# random_state ensures same results every time we run it
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ==============================
# MODEL CREATION
# ==============================

# Create Decision Tree model
# max_depth=5 limits complexity (prevents overfitting)
# class_weight="balanced" helps handle imbalanced dataset (very few fraud cases)
model = DecisionTreeClassifier(max_depth=5, class_weight="balanced")


# ==============================
# TRAIN MODEL
# ==============================

# Train the model using training data
# The model learns patterns between X and y
model.fit(X_train, y_train)


# ==============================
# TEST MODEL
# ==============================

# Use trained model to predict results for test data
predictions = model.predict(X_test)

# Calculate how accurate the model is
accuracy = accuracy_score(y_test, predictions)

# Create confusion matrix (used to analyze performance)
# Format:
# [[True Negative, False Positive],
#  [False Negative, True Positive]]
cm = confusion_matrix(y_test, predictions)


# ==============================
# MENU LOOP (USER INTERFACE)
# ==============================

# Loop keeps program running until user chooses to exit
while True:
    print("\n====================================")
    print("1. Test transaction")
    print("2. Show model accuracy")
    print("3. Exit")
    print("====================================")

    # Get user choice
    choice = input("Enter choice (1-3): ")

    # ==========================
    # OPTION 1: TEST TRANSACTION
    # ==========================
    if choice == "1":
        try:
            # Get valid ranges from dataset (helps user avoid invalid input)
            min_time = data["Time"].min()
            max_time = data["Time"].max()
            min_amount = data["Amount"].min()
            max_amount = data["Amount"].max()

            # Display valid ranges
            print(f"\nTime range: {min_time} - {max_time}")
            print(f"Amount range: {min_amount} - {max_amount}")

            # Get user input
            user_time = float(input("Enter transaction time: "))
            user_amount = float(input("Enter transaction amount: "))

            # Validate input (prevent bad data)
            if not (min_time <= user_time <= max_time):
                raise ValueError("Time out of range.")

            if not (min_amount <= user_amount <= max_amount):
                raise ValueError("Amount out of range.")

            # Prepare user input for model (must be 2D list)
            user_data = [[user_time, user_amount]]

            # Make prediction
            prediction = model.predict(user_data)

            # Get probability (confidence level)
            probability = model.predict_proba(user_data)

            print("\n====================================")

            # If prediction = 1 → Fraud
            if prediction[0] == 1:
                print("⚠️ FRAUD DETECTED!")
                print(f"Confidence: {max(probability[0]) * 100:.2f}%")

                # Simple explanation for user
                print("\nAI Explanation:")
                print("- Unusual transaction pattern detected")
                print("- Amount or timing differs from normal behavior")

            # If prediction = 0 → Not Fraud
            else:
                print("✅ Transaction is SAFE")
                print(f"Confidence: {max(probability[0]) * 100:.2f}%")

                print("\nAI Explanation:")
                print("- Transaction matches normal behavior")

            print("====================================")

        # If something goes wrong (bad input, etc.)
        except Exception as e:
            print("\n❌ Error:", e)
            print("Please follow the input ranges.")

    # ==========================
    # OPTION 2: SHOW ACCURACY
    # ==========================
    elif choice == "2":

        # Print model accuracy
        print("\n📊 Model Accuracy:")
        print(f"{accuracy * 100:.2f}%")

        # Print confusion matrix
        print("\nConfusion Matrix:")
        print("TN  FP")
        print("FN  TP")
        print(cm)

    # ==========================
    # OPTION 3: EXIT
    # ==========================
    elif choice == "3":
        print("\n👋 Exiting program...")
        break

    # If user enters invalid menu option
    else:
        print("\n❌ Invalid choice. Please enter 1, 2, or 3.")