# Procédure – Confidentialité, sécurité et LLM local

## Données et identifiants

Les données Olist sont des données publiques anonymisées. Elles contiennent néanmoins des identifiants de commande, de client et de vendeur ainsi qu'une localisation approximative par préfixe postal. Les identifiants servent aux jointures et ne sont pas utilisés comme variables du modèle. La localisation sert uniquement à calculer la distance entre le vendeur et le client.

## Traitement local du modèle

Le modèle de prédiction s'exécute localement dans l'API ou dans l'interface. Aucune commande, aucune probabilité et aucun extrait de procédure n'est envoyé à un service externe. Les questions de l'assistant sont traitées par un LLM local via Ollama, installé sur la même machine. L'URL d'Ollama doit pointer sur localhost, 127.0.0.1, ::1 ou host.docker.internal (passerelle locale de Docker) ; une adresse distante est refusée.

## Contrôle d'accès à l'API

Les routes de prédiction, de prédiction par lot et de l'assistant exigent l'en-tête X-API-Key. Sans clé ou avec une clé incorrecte, l'API répond 401. La clé attendue est lue dans la variable d'environnement RETARD_API_KEY, qui doit être non vide : aucune clé par défaut n'est acceptée et l'API refuse de démarrer si elle manque. Elle ne doit jamais être partagée dans un document ou un dépôt public.

## Bonnes pratiques

Ne pas déposer de données clients réelles dans un dépôt public. Ne pas configurer l'assistant vers un modèle cloud. En cas de fuite suspectée d'une clé, la remplacer immédiatement et vérifier les journaux d'accès.
