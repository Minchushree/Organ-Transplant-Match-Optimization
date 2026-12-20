import pandas as pd
import numpy as np
import os

np.random.seed(42)

def generate_dataset(n=6000):
    data = []

    blood_types = ['compatible', 'incompatible']
    hla = ['low', 'medium', 'high']
    cross = ['positive', 'negative']
    organs = ['kidney', 'liver', 'heart', 'lung']

    for _ in range(n):
        donor_age = np.random.randint(18, 65)
        recipient_age = np.random.randint(18, 75)
        urgency = np.random.uniform(0, 10)
        organ_quality = np.random.uniform(40, 100)
        bmi_diff = np.random.uniform(0, 15)
        distance = np.random.uniform(10, 2000)
        ischemia = np.random.uniform(1, 20)
        waitlist = np.random.randint(1, 1000)

        bt = np.random.choice(blood_types)
        hla_match = np.random.choice(hla)
        cross_match = np.random.choice(cross)
        organ = np.random.choice(organs)

        age_diff = abs(donor_age - recipient_age)

        # Improved risk score
        risk = (
            urgency * 0.4 +
            organ_quality * 0.3 -
            ischemia * 1.5 -
            distance * 0.001 +
            (10 if hla_match == 'high' else 5 if hla_match == 'medium' else 0)
        )

        # Balanced labeling logic
        score = 0

        if bt == 'compatible':
            score += 2
        if cross_match == 'negative':
            score += 2
        if hla_match == 'high':
            score += 2
        elif hla_match == 'medium':
            score += 1
        if organ_quality > 70:
            score += 2
        if ischemia < 10:
            score += 1

        # FINAL LABEL (balanced)
        match = 1 if score >= 5 else 0

        data.append([
            donor_age, recipient_age, urgency, organ_quality,
            bmi_diff, distance, ischemia, waitlist,
            bt, hla_match, cross_match, organ,
            age_diff, risk, match
        ])

    df = pd.DataFrame(data, columns=[
        'donor_age','recipient_age','urgency_score','donor_organ_quality',
        'bmi_difference','geographical_distance','cold_ischemia_time',
        'waitlist_duration','blood_type_compatibility','hla_match',
        'cross_match_result','organ_type','age_difference','risk_score','match'
    ])

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/dataset.csv", index=False)

    print("Dataset created successfully")

    # SHOW CLASS BALANCE
    print("\nClass Distribution:")
    print(df["match"].value_counts())

if __name__ == "__main__":
    generate_dataset()