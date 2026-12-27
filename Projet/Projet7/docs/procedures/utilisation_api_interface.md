# Procédure – Utilisation de l'interface et de l'API

## Interface Streamlit

L'interface comporte deux onglets : prédiction des commandes et assistant procédures. Dans l'onglet de prédiction, l'utilisateur dépose un fichier CSV contenant une ligne par commande, avec le séparateur virgule ou point-virgule, ou colle une liste JSON en mode avancé. Après le clic sur le bouton de prédiction, les commandes sont classées par risque et le tableau peut être exporté en CSV.

## Colonnes du CSV

Le fichier doit contenir les 11 colonnes du contrat : promised_days, purchase_weekday, purchase_month, distance_km, weight_g, volume_cm3, price, freight_value, category, seller_past_orders et seller_past_late_rate. Les colonnes supplémentaires, comme order_id, sont ignorées. Une valeur numérique invalide ou hors bornes interrompt le traitement avec un message indiquant la ligne concernée.

## Routes de l'API

La route GET /health est publique et indique si le modèle est chargé. La route POST /v1/predict renvoie la probabilité de retard d'une commande. La route POST /v1/predict/batch renvoie le classement, les rangs et les alertes du top 10 % pour une liste de commandes. La route POST /v1/assistant répond aux questions sur les procédures avec leurs sources. Les trois routes POST exigent l'en-tête X-API-Key ; la clé attendue est lue dans RETARD_API_KEY, obligatoire et sans valeur par défaut.

## Commande Docker

L'application complète se lance avec docker compose up --build après avoir défini RETARD_API_KEY dans .env (valeur non vide obligatoire). L'API est exposée sur le port 8000 et l'interface sur le port 8501. Le dossier models est monté dans les conteneurs pour fournir model.joblib ; le dossier results est monté dans l'interface pour fournir le fichier d'exemples.
