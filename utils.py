import logging

def get_logger(name):
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        sh = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        sh.setFormatter(formatter)
        logger.addHandler(sh)
    return logger

def validate_symptoms(input_symptoms, known_symptoms):
    """
    Input validation: Checks for unknown symptoms and removes duplicates.
    """
    valid = []
    unknown = []
    for s in sorted(list(set(input_symptoms))):
        if s in known_symptoms:
            valid.append(s)
        else:
            unknown.append(s)
    return valid, unknown
