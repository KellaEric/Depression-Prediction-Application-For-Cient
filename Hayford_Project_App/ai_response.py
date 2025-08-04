def generate_ai_response(user_input):
    """Generate responses to common questions about the app"""
    user_input = user_input.lower()
    
    help_responses = {
        "upload": "To upload your dataset, use the file uploader in the sidebar. The app accepts CSV files with your depression-related data.",
        "target": "The target variable is what you're trying to predict (usually 'Depression'). Select it from the dropdown in the main panel.",
        "features": "Feature variables are the inputs the model uses to make predictions. Select them using the multiselect box.",
        "accuracy": "Accuracy shows what percentage of predictions were correct. The slider lets you set minimum acceptable accuracy.",
        "log loss": "Logarithmic Loss measures prediction confidence. Lower values are better. Use the slider to set your maximum threshold.",
        "model": "This app uses a Random Forest classifier trained over 20 iterations to ensure stability. It handles both numeric and categorical data.",
        "metrics": "The app shows Accuracy, Log Loss, AUC, Precision, Recall, and F1 Score to evaluate model performance from different perspectives.",
        "confusion": "The confusion matrix shows true/false positives and negatives. It helps understand where the model makes mistakes.",
        "roc": "The ROC curve visualizes the trade-off between true positive rate and false positive rate at different classification thresholds.",
        "default": "I'm here to help with the Depression Prediction App. You can ask about: uploading data, selecting variables, understanding metrics, or interpreting results."
    }
    
    # Check for keywords in the user input
    for keyword in help_responses:
        if keyword in user_input:
            return help_responses[keyword]
    
    return help_responses["default"]