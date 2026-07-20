REMEDY_DB = {
    "Flu": {
        "severity": "Moderate",
        "remedies": ["Take plenty of rest", "Use over-the-counter pain relievers"],
        "precautions": ["Wash hands frequently", "Wear a mask", "Avoid cold drinks"],
        "diet": ["Warm soups", "Ginger tea", "Vitamin C rich fruits"],
        "hydration": "Drink at least 3 liters of water/fluids daily.",
        "urgency": "Consult doctor if fever lasts more than 3 days.",
        "emergency_signs": ["Difficulty breathing", "Persistent chest pain"]
    },
    "COVID-19": {
        "severity": "High",
        "remedies": ["Isolate yourself", "Take prescribed antivirals if advised"],
        "precautions": ["Strict quarantine", "Monitor oxygen levels daily", "Wear N95 mask"],
        "diet": ["High protein diet", "Warm liquids"],
        "hydration": "Frequent sips of warm water.",
        "urgency": "Consult a doctor immediately for assessment.",
        "emergency_signs": ["Oxygen saturation < 94%", "Severe breathlessness", "Bluish lips"]
    },
    "Malaria": {
        "severity": "High",
        "remedies": ["Antimalarial medication strictly as prescribed"],
        "precautions": ["Use mosquito nets", "Use mosquito repellents"],
        "diet": ["Easily digestible food", "Papaya leaves extract"],
        "hydration": "Electrolyte rich fluids.",
        "urgency": "Immediate medical attention required.",
        "emergency_signs": ["High fever with chills", "Severe vomiting", "Impaired consciousness"]
    },
    "Dengue": {
        "severity": "High",
        "remedies": ["Avoid NSAIDs like Ibuprofen", "Take Paracetamol for fever"],
        "precautions": ["Prevent mosquito bites", "Monitor platelet count"],
        "diet": ["Papaya leaf juice", "Kiwi", "Pomegranate"],
        "hydration": "Extremely crucial - ORS, coconut water.",
        "urgency": "Immediate consultation. Monitor blood picture.",
        "emergency_signs": ["Bleeding gums", "Severe abdominal pain", "Continuous vomiting"]
    },
    "Typhoid": {
        "severity": "Moderate",
        "remedies": ["Complete the course of antibiotics", "Bed rest"],
        "precautions": ["Drink boiled/purified water", "Avoid street food"],
        "diet": ["Bland diet", "Boiled vegetables", "Avoid spicy food"],
        "hydration": "Boiled water, soups.",
        "urgency": "Consult doctor for proper antibiotics.",
        "emergency_signs": ["High prolonged fever", "Severe diarrhea"]
    },
    "Common Cold": {
        "severity": "Low",
        "remedies": ["Steam inhalation", "Saline nasal drops"],
        "precautions": ["Cover mouth while coughing", "Hand hygiene"],
        "diet": ["Warm foods", "Honey and lemon"],
        "hydration": "Adequate warm water.",
        "urgency": "Self-limiting, consult if symptoms persist > 7 days.",
        "emergency_signs": ["Ear ache", "Wheezing"]
    },
    "Asthma": {
        "severity": "Moderate",
        "remedies": ["Use inhaler as prescribed", "Breathing exercises"],
        "precautions": ["Avoid dust, smoke, and cold air", "Identify triggers"],
        "diet": ["Anti-inflammatory foods", "Avoid cold items"],
        "hydration": "Normal hydration.",
        "urgency": "Consult pulmonologist if attacks are frequent.",
        "emergency_signs": ["Inhaler not working", "Gasping for breath", "Inability to speak sentences"]
    },
    "Food Poisoning": {
        "severity": "Moderate",
        "remedies": ["Rest your stomach", "Take anti-nausea meds if prescribed"],
        "precautions": ["Maintain food hygiene", "Check expiry dates"],
        "diet": ["BRAT diet (Bananas, Rice, Applesauce, Toast)", "Strictly avoid dairy initially"],
        "hydration": "Oral Rehydration Salts (ORS) is mandatory to prevent dehydration.",
        "urgency": "Consult if unable to keep fluids down.",
        "emergency_signs": ["Blood in stool", "Signs of severe dehydration", "Fever > 102F"]
    }
}

def get_remedy(disease):
    return REMEDY_DB.get(disease, {
        "severity": "Unknown",
        "remedies": ["Consult a medical professional for advice."],
        "precautions": ["Maintain hygiene and rest."],
        "diet": ["Eat a healthy, balanced diet."],
        "hydration": "Stay hydrated.",
        "urgency": "Consult doctor to be safe.",
        "emergency_signs": ["Loss of consciousness", "Severe pain"]
    })
