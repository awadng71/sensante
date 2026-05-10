import pandas as pd

# ===== CHARGER LE DATASET =====
# Correction du chemin d'accès (suppression des espaces)
df = pd.read_csv("data/patients_dakar.csv")

# ===== VERIFIER LES DIMENSIONS =====
# Suppression des espaces entre df, le point et shape
print(f"Dataset : {df.shape[0]} patients, {df.shape[1]} colonnes")

# Liste des colonnes
print(f"\nColonnes : {list(df.columns)}")

# ===== DIAGNOSTICS =====
# Correction de la clé ' diagnostic ' en 'diagnostic' (sans espaces internes)
print(f"\nDiagnostics :\n{df['diagnostic'].value_counts()}")

from sklearn.preprocessing import LabelEncoder

# ===== ENCODER LES VARIABLES CATEGORIQUES =====
# Le modèle ne comprend que des nombres !
le_sexe = LabelEncoder()
le_region = LabelEncoder()

# Nettoyage des espaces dans les noms de colonnes et application du transform
df['sexe_encoded'] = le_sexe.fit_transform(df['sexe'])
df['region_encoded'] = le_region.fit_transform(df['region'])

# ===== DEFINIR LES FEATURES (X) ET LA CIBLE (y) =====
# Liste des colonnes sans espaces superflus
feature_cols = [
    'age', 'sexe_encoded', 'temperature', 'tension_sys',
    'toux', 'fatigue', 'maux_tete', 'region_encoded'
]

X = df[feature_cols]
y = df['diagnostic']

# Affichage des dimensions pour vérification
print(f"Features : {X.shape}")  # Doit afficher (500, 8)
print(f"Cible    : {y.shape}")  # Doit afficher (500,)

from sklearn.model_selection import train_test_split

# ===== DECOUPAGE DES DONNEES =====
# 80% pour l'entrainement, 20% pour le test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      # 20% pour le test
    random_state=42,    # Pour avoir les mêmes résultats à chaque fois
    stratify=y          # Garder les mêmes proportions de diagnostics
)

# Affichage des résultats
print(f"Entrainement : {X_train.shape[0]} patients")
print(f"Test         : {X_test.shape[0]} patients")
from sklearn.ensemble import RandomForestClassifier

# ===== CREER LE MODELE =====
model = RandomForestClassifier(
    n_estimators=100,  # 100 arbres de décision
    random_state=42    # Reproductibilité
)

# ===== ENTRAINER LE MODELE =====
# Suppression des espaces autour du point pour l'appel de fit()
model.fit(X_train, y_train)

print("Modele entraine !")

# ===== VERIFICATIONS =====
# Correction de model . n_estimators en model.n_estimators
print(f"Nombre d'arbres     : {model.n_estimators}")
print(f"Nombre de features   : {model.n_features_in_}")
print(f"Classes              : {list(model.classes_)}")

# ===== PREDIRE SUR LES DONNEES DE TEST =====
# Suppression des espaces : model.predict() au lieu de model . predict
y_pred = model.predict(X_test)

# ===== COMPARER LES 10 PREMIERES PREDICTIONS =====
# Nettoyage des espaces dans le dictionnaire et les accès aux index
comparison = pd.DataFrame({
    'Vrai diagnostic': y_test.values[:10],
    'Prediction': y_pred[:10]
})

print("--- Comparaison des 10 premiers résultats ---")
print(comparison)

from sklearn.metrics import accuracy_score

# ===== CALCULER LE SCORE D'EXACTITUDE =====
# Suppression des espaces entre la fonction et les parenthèses
accuracy = accuracy_score(y_test, y_pred)

# Affichage du résultat avec un formatage en pourcentage
print(f"Accuracy : {accuracy:.2%}")

from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# ===== MATRICE DE CONFUSION =====
# Suppression des espaces superflus
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

print("Matrice de confusion :")
print(cm)

# ===== RAPPORT DE CLASSIFICATION =====
print("\nRapport de classification :")
print(classification_report(y_test, y_pred))

import os
os.makedirs('figures', exist_ok=True)
# ===== VISUALISER AVEC SEABORN =====
plt.figure(figsize=(8, 6))

# Suppression des espaces dans les paramètres et les noms de variables
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='Blues',
    xticklabels=model.classes_, 
    yticklabels=model.classes_
)

plt.xlabel('Prediction du modele')
plt.ylabel('Vrai diagnostic')
plt.title('Matrice de confusion - SenSante')
plt.tight_layout()

# Correction du chemin de sauvegarde (attention au dossier 'figures/')
# Assure-toi que le dossier 'figures' existe avant de lancer le code !
plt.savefig('figures/confusion_matrix.png', dpi=150)

plt.show()

print("Figure sauvegardee dans figures/confusion_matrix.png")

import joblib
import os

# ===== SAUVEGARDE DU MODELE =====
# Créer le dossier models/ s'il n'existe pas
os.makedirs("models", exist_ok=True)

# Sérialiser le modèle
joblib.dump(model, "models/model.pkl")

# Vérifier la taille du fichier
size = os.path.getsize("models/model.pkl")

print(f"Modele sauvegarde : models/model.pkl")
print(f"Taille            : {size / 1024:.1f} Ko")

# ===== SAUVEGARDER LES ENCODEURS (indispensables pour les nouvelles données) =====
# Suppression des espaces dans les noms de fichiers
joblib.dump(le_sexe, "models/encoder_sexe.pkl")
joblib.dump(le_region, "models/encoder_region.pkl")

# ===== SAUVEGARDER LA LISTE DES FEATURES (pour référence) =====
joblib.dump(feature_cols, "models/feature_cols.pkl")

print("Encodeurs et metadata sauvegardes.")

# ===== SIMULER L'API DU LAB 3 =====
# Charger le modèle et les encodeurs DEPUIS LE DISQUE
model_loaded = joblib.load("models/model.pkl")
le_sexe_loaded = joblib.load("models/encoder_sexe.pkl")
le_region_loaded = joblib.load("models/encoder_region.pkl")

# Vérification du succès du rechargement
print(f"Modele recharge : {type(model_loaded).__name__}")
print(f"Classes         : {list(model_loaded.classes_)}")

# ===== UN NOUVEAU PATIENT ARRIVE AU CENTRE DE SANTE DE MEDINA =====
nouveau_patient = {
    'age': 28,
    'sexe': 'F',
    'temperature': 39.5,
    'tension_sys': 110,
    'toux': True,
    'fatigue': True,
    'maux_tete': True,
    'region': 'Dakar'
}

# 1. Encoder les valeurs catégoriques (Transformation du texte en nombres)
# On utilise .transform() et non .fit_transform() car l'encodeur est déjà entraîné
sexe_enc = le_sexe_loaded.transform([nouveau_patient['sexe']])[0]
region_enc = le_region_loaded.transform([nouveau_patient['region']])[0]

# 2. Préparer le vecteur de features (L'ordre doit être identique au X_train)
features = [
    nouveau_patient['age'],
    sexe_enc,
    nouveau_patient['temperature'], 
    nouveau_patient['tension_sys'],
    int(nouveau_patient['toux']),    # Conversion du booléen True/False en 1/0
    int(nouveau_patient['fatigue']), 
    int(nouveau_patient['maux_tete']),
    region_enc
]

# 3. Prédire le diagnostic et les probabilités
diagnostic = model_loaded.predict([features])[0]
probas = model_loaded.predict_proba([features])[0]
proba_max = probas.max()

# 4. Affichage des résultats
print(f"\n--- Resultat du pre-diagnostic ---")
print(f"Patient      : {nouveau_patient['sexe']}, {nouveau_patient['age']} ans")
print(f"Diagnostic   : {diagnostic}")
print(f"Probabilite  : {proba_max:.1%}")

print(f"\nProbabilites par classe :")
for classe, proba in zip(model_loaded.classes_, probas):
    bar = '#' * int(proba * 30)
    print(f"{classe:10s} : {proba:.1%} {bar}")

# ===== UN NOUVEAU PATIENT ARRIVE AU CENTRE DE SANTE DE MEDINA =====
nouveau_patient = {
    'age': 64,
    'sexe': 'M',
    'temperature': 37,
    'tension_sys': 110,
    'toux': True,
    'fatigue': False,
    'maux_tete': False,
    'region': 'Dakar'
}

# 1. Encoder les valeurs catégoriques (Transformation du texte en nombres)
# On utilise .transform() et non .fit_transform() car l'encodeur est déjà entraîné
sexe_enc = le_sexe_loaded.transform([nouveau_patient['sexe']])[0]
region_enc = le_region_loaded.transform([nouveau_patient['region']])[0]

# 2. Préparer le vecteur de features (L'ordre doit être identique au X_train)
features = [
    nouveau_patient['age'],
    sexe_enc,
    nouveau_patient['temperature'], 
    nouveau_patient['tension_sys'],
    int(nouveau_patient['toux']),    # Conversion du booléen True/False en 1/0
    int(nouveau_patient['fatigue']), 
    int(nouveau_patient['maux_tete']),
    region_enc
]

# 3. Prédire le diagnostic et les probabilités
diagnostic = model_loaded.predict([features])[0]
probas = model_loaded.predict_proba([features])[0]
proba_max = probas.max()

# 4. Affichage des résultats
print(f"\n--- Resultat du pre-diagnostic ---")
print(f"Patient      : {nouveau_patient['sexe']}, {nouveau_patient['age']} ans")
print(f"Diagnostic   : {diagnostic}")
print(f"Probabilite  : {proba_max:.1%}")

print(f"\nProbabilites par classe :")
for classe, proba in zip(model_loaded.classes_, probas):
    bar = '#' * int(proba * 30)
    print(f"{classe:10s} : {proba:.1%} {bar}")


# ===== ANALYSE DE L'IMPORTANCE DES FEATURES =====
importances = model.feature_importances_

# Création d'une liste triée des caractéristiques par importance
feature_importance_list = sorted(
    zip(feature_cols, importances), 
    key=lambda x: x[1], 
    reverse=True
)

print("--- Importance des variables dans le diagnostic ---")
for name, imp in feature_importance_list:
    # Création d'une barre visuelle pour l'importance
    bar = "=" * int(imp * 50)
    print(f"{name:15s} : {imp:.1%} {bar}")