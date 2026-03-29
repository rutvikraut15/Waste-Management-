import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.svm import SVC

# Define the main function
def main():
    # Load the dataset
    cancer = load_breast_cancer()
    X = cancer.data[:, :2]  # Select the first two features
    y = cancer.target       # Labels

    # Build the SVM model
    svm = SVC(kernel="rbf", gamma=0.5, C=1.0)

    # Train the model
    svm.fit(X, y)

    # Plot the decision boundary
    DecisionBoundaryDisplay.from_estimator(
        svm,
        X,
        response_method="predict",
        cmap=plt.cm.Spectral,
        alpha=0.8,
        xlabel=cancer.feature_names[0],
        ylabel=cancer.feature_names[1],
    )

    # Scatter plot of data points
    plt.scatter(X[:, 0], X[:, 1], 
                c=y, 
                s=20, edgecolors="k")
    
    # Show the plot
    plt.show()

# Ensure the script runs only when executed directly
if __name__ == "__main__":
    main()