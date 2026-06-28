def calculate_risk(tumor_type, wt_volume_cm3, growth_rate=0.05):
    """
    Computes a composite clinical risk score 0 - 100 based on diagnosis,
    tumor volume size, and historical growth curve logic.
    """
    score = 0
    # Base risk on pathology type
    if tumor_type == "Glioma":
        score += 40
    elif tumor_type == "Pituitary":
        score += 25
    else:  # Meningioma (often benign)
        score += 15
        
    # Scale risk dynamically via gross tumor volume
    score += min(wt_volume_cm3 / 2.0, 40)
    
    # Exponential growth rate contribution
    score += growth_rate * 200
    
    score = min(max(int(score), 0), 100)
    
    # Risk categorization logic
    if score < 25:
        category = "LOW"
    elif score < 50:
        category = "MODERATE"
    elif score < 75:
        category = "HIGH"
    else:
        category = "CRITICAL"
        
    return score, category
