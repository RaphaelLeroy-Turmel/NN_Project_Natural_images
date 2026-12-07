# Neural Network CNN : classification d'images

Projet d'équipe (3 étudiants, ESILV) : classification d'images avec un CNN sur le dataset **Natural Images** (Kaggle, `prasunroy/natural-images`).

- 8 classes : airplane, car, cat, dog, flower, fruit, motorbike, person
- 6 899 images, répartition légèrement déséquilibrée (de 702 à 1 000 images par classe)

## Attendus du projet

- Un modèle de classification basé sur un CNN
- Au moins une approche de transfer learning
- Des expériences ou améliorations supplémentaires
- Présentation finale du projet, puis questions orales individuelles sur le code, les choix d'implémentation et les concepts

## Répartition du travail

| Membre | Piste | Contenu |
|---|---|---|
| Pierre-Louis | **A** : CNN from scratch | Baseline construit à la main, avec et sans data augmentation |
| Florentin | **B** : Transfer learning (extraction de features) | Backbone pré-entraîné gelé + nouvelle tête de classification |
| Raphaël | **C** : Fine-tuning | Dégel des dernières couches d'un backbone, éventuellement un second modèle |

## Structure du projet

Les fichiers communs n'ont pas de préfixe. Les fichiers propres à une piste commencent par
`a_`, `b_` ou `c_` (dans `src/`) ou s'appellent `run_<piste>.py` (à la racine).

```text
main.py                  # vérification du socle commun
run_a.py                 # piste A : configurations (grille, présélection, finalistes)
run_b.py                 # piste B : idem
run_c.py                 # piste C : idem
compare_all.py           # comparaison finale des finalistes des 3 pistes -> results/comparison/
show_pollution.py        # exemples d'images avant / après pollution
requirements.txt
splits.csv               # split train / validation / test partagé
Data_Exploration.ipynb
data/
    train/  valid/  test/
src/
    data_load.py         # commun : chargement des images (load_images, IMAGE_SIZE)
    degradation.py       # commun : dégradation des images (flou, pixelisation, masque) et bruit sur les labels
    evaluation.py        # commun : métriques et format de sortie commun
    training.py          # commun : noms des runs, pollution, entraînement, sauvegarde, rechargement
    runner.py            # commun : un processus par run, reprise après crash
    protocol.py          # commun : étapes du protocole (tune, summary, seeds, test, robustness...)
    robustness.py        # commun : évaluation sur le test dégradé
    results.py           # commun : lecture des résultats, moyennes, intervalle de confiance, McNemar
    plots.py             # commun : figures
    a_model.py           # piste A : CNN from scratch
    b_model.py           # piste B : MobileNetV2 gelé
    c_model.py           # piste C : MobileNetV2 gelé puis dégel des dernières couches
results/
    <nom_du_run>/        # un dossier par run, jamais écrasé
        config.yaml              # configuration complète, paramètres, temps d'entraînement
        weights.weights.h5       # poids, non versionnés dans Git
        train_loss.csv, valid_loss.csv
        valid_output.json, valid_predictions.csv
        test_output.json, test_predictions.csv   # finalistes seulement
        robustness.csv                           # finalistes seulement
    finalistes_<piste>.md
    comparison/          # sorties de compare_all.py
```

Format commun de `<split>_output.json` : `loss`, `accuracy`, `f1_macro`, `n_errors`,
`n_images`, `class_names`, `confusion_matrix` (vraies classes en lignes). `<split>_predictions.csv` :
une ligne par image (`y_true`, `y_pred`), pour comparer deux modèles image par image (test de McNemar).

Nom des runs : `<piste>_<modèle>[_pat<patience>]_<pollution>_seed<seed>`, par exemple
`C_mobilenetv2_unfreeze30layers_lr0.0001_masque25r_frac50_seed42` (piste C, 30 couches dégelées,
lr 1e-4, 50 % des images d'entraînement avec un carré noir couvrant 25 % de l'image à une
position aléatoire, seed 42). Pollution : `clean`, `masque<% de l'image>[r]_frac<% des images>`,
`flou<rayon>_frac<%>`, `pix<taille>_frac<%>` ou `labels<% de labels faux>`. Tout ce qui change
l'entraînement est dans le nom : un run déjà terminé n'est jamais relancé.

## Lancer les expériences

Les trois pistes utilisent les mêmes étapes, depuis la racine du dépôt :

```bash
python run_c.py tune            # 1. grille de réglage, seed 42, validation seulement (test NON lu)
python run_c.py summary         # 2. résultats de validation, moyenne ± écart-type
python run_c.py seeds           # 3. présélection rejouée avec les seeds 42, 43, 44
python run_c.py test            # 4. finalistes mesurés sur le test propre
python run_c.py robustness      # 5. finalistes évalués sur le test dégradé (sans réentraîner)
python run_c.py trainpollution  # 6. finalistes réentraînés avec 50 % du train masqué
python run_c.py labels          # 7. finalistes réentraînés avec 10 à 70 % de labels faux
python run_c.py final           # étapes 4 à 7 à la suite
python compare_all.py           # comparaison des 3 pistes, quand toutes ont fait `final`
```

Remplacer `run_c.py` par `run_a.py` ou `run_b.py` pour les autres pistes. Après un crash,
relancer la même commande : les runs terminés sont sautés.

## Étapes

### 1. Socle commun (ensemble)

- Installer l'environnement et télécharger le dataset avec `kagglehub`
- Explorer le dataset (nombre de classes, tailles, répartition)
- Créer **un split unique** train / validation / test, stratifié, avec une seed fixe, sauvegardé dans un fichier CSV partagé
- Fixer une **taille d'image commune** (128 × 128 pixels, RGB)
- Fixer les **métriques communes** : accuracy, F1 macro, matrice de confusion (calculées sur le même jeu de test)
- Écrire un module de chargement des données partagé, utilisé par tous
- Choisir un format de résultats commun (un fichier JSON ou CSV par expérience : modèle, hyperparamètres, métriques)

### 2. Pistes en parallèle (chacun sa piste)

- Régler les modèles de sa piste sur la validation (le test n'est pas évalué), avec le split et les métriques communes
- Tester des variantes (learning rate, optimiseur, dropout, augmentation...) et noter combien de configurations ont été essayées
- Désigner un finaliste par catégorie de modèle, puis le mesurer sur le test avec plusieurs seeds (voir le protocole expérimental commun)
- Sauvegarder les résultats au format commun

### 3. Analyse commune

- Tableau comparatif des finalistes (métriques sur le test, temps d'entraînement, nombre de paramètres)
- Étude de pollution : les finalistes rejoués à des niveaux de pollution croissants, courbes des trois pistes sur les mêmes axes
- Comparaison des courbes d'apprentissage
- Analyse des erreurs : quelles classes sont confondues et pourquoi
- Expériences supplémentaires (ex. ablation de la data augmentation, visualisation de type Grad-CAM)

### 4. Préparation de la présentation finale

- Rédiger la présentation et les résultats principaux
- Séance de préparation à l'oral : chacun explique son code aux deux autres
- S'entraîner à répondre aux questions « pourquoi ce choix ? » sur **tout** le projet, pas seulement sur sa piste

## Protocole expérimental commun

Ce protocole s'applique aux trois pistes, pour que leurs résultats soient comparables. Les valeurs marquées *(proposition)* sont à valider ensemble.

| Règle | Pourquoi |
|---|---|
| Un seul split (`splits.csv`) pour tous les modèles et toutes les pistes | Comparaison équitable, et image par image |
| La validation sert à choisir, le test sert à mesurer. Le test n'est lu que pour les finalistes et pour l'étude de pollution | Si l'on choisit d'après le test, son score devient optimiste |
| Critère principal : loss de validation. Contrôles : F1 macro et matrice de confusion. L'accuracy est rapportée mais ne tranche pas | Avec environ 1 000 images de validation, une image vaut 0,1 point et l'accuracy est déjà à 99 % |
| Arrêt anticipé : loss de validation, restauration des meilleurs poids, patience 3 (10 pour la piste A, dont la loss de validation est bruitée au début) | Avec une patience de 3, les CNN from scratch s'arrêtaient à l'époque 7-9 sur 40 |
| Si deux variantes sont dans le bruit, on garde la plus simple ou la moins coûteuse | On ne paie pas une complexité pour un gain indistinguable du hasard |
| 3 seeds (42, 43, 44, *proposition*), moyenne ± écart-type, jamais la meilleure seed | Mesure la variabilité due à l'entraînement |
| Budget de réglage comparable : chaque piste note le nombre de configurations essayées | Plus on essaie de variantes sur la validation, plus on la sur-ajuste |
| Pollution (`src/degradation.py`), pixels bruts avant normalisation, mêmes niveaux et mêmes seeds pour tous : 1. test propre ; 2. test dégradé sans réentraîner (masque centré de 10, 25, 40 % de l'image, flou de rayon 1 à 3, pixelisation 64 à 16 px) ; 3. réentraînement avec 50 % du train masqué (25 % de l'image, position aléatoire) ; 4. réentraînement avec 10 à 70 % de labels faux | Courbes superposables entre les pistes, et des courbes qui bougent : avec un test propre, polluer le train seul ne change presque rien |
| Pas de ré-optimisation des hyperparamètres par niveau de pollution | Chaque courbe montre uniquement l'effet de la pollution |

Déroulé : 1. régler sur la validation, 2. présélectionner, 3. choisir un finaliste par catégorie avec plusieurs seeds, 4. mesurer les finalistes sur le test, 5. étude de pollution, 6. analyse commune. Les finalistes sont désignés et partagés avant de lire un seul score de test.

## Règles d'équipe

- Tout le monde utilise le même split, la même taille d'image, les mêmes métriques et le protocole expérimental commun
- Un dépôt Git partagé, une branche par piste
- Les fichiers partagés (`src/degradation.py`, `src/data_load.py`, `src/evaluation.py`, `README.md`, `requirements.txt`) ne se modifient qu'après avoir prévenu l'équipe
- Chaque membre doit comprendre et pouvoir expliquer l'ensemble du projet

## Vérifier le socle commun

Depuis la racine du dépôt, installez les dépendances avec
`python -m pip install -r requirements.txt`. Préparez les dossiers
`data/train`, `data/valid` et `data/test` avec la cellule de copie du
notebook et le fichier partagé `splits.csv`.

Lancez `python main.py` pour vérifier les effectifs, les fichiers et les
deux méthodes de redimensionnement sur la validation. Le redimensionnement
direct sert de référence. L'option avec marges conserve les proportions.
Les deux méthodes utilisent les mêmes chemins et le même ordre de classes.
Les pixels restent entre 0 et 255 au chargement.

Pour sauvegarder une expérience, utilisez `save_results` dans
`src/evaluation.py`. La matrice de confusion utilise les classes du
chargeur dans l'ordre alphabétique, avec les vraies classes en lignes et
les prédictions en colonnes.

## Piste A : CNN from scratch

Lanceur : `run_a.py`. Le notebook `notebooks/archive_a_exploration.ipynb` garde la première
version de la piste A (patience 3) et ses sorties ; il utilise l'ancien code et n'est plus relancé.

Modèle : 4 blocs `Conv2D-BatchNorm-ReLU-MaxPool` (32, 64, 128, 128 filtres), global average
pooling, `Dense(128)`, dropout 0,3, softmax. 259 784 paramètres. Les pixels sont ramenés entre 0
et 1 dans le modèle (`Rescaling(1/255)`). Deux catégories : sans et avec data augmentation
(flip horizontal, rotation, zoom, contraste).

Finalistes de la première version (`results/finalistes_A.md`), patience 3, à relancer avec une
patience de 10 :

| Finaliste | Accuracy test | F1 macro test |
|---|---|---|
| sans augmentation | 83,2 % ± 7,4 | 0,814 ± 0,076 |
| avec augmentation | 82,3 % ± 3,0 | 0,807 ± 0,028 |

Moyenne ± écart-type sur les seeds 42, 43, 44. Les autres résultats sont dans `results/` :
`test_A.csv`, `confusion_A.png`, `pollution_A.csv`, `pollution_A.png` et les dossiers
`*_robustness/`.

## Piste B : transfer learning (extraction de features)

Lanceur : `run_b.py`. Modèle : MobileNetV2 pré-entraîné sur ImageNet et gelé, global average
pooling, `Dense(8)` softmax (10 248 paramètres entraînables). Deux variantes de redimensionnement :
direct et avec marges (`padding`). Le finaliste choisi sur la validation est `padding`
(`results/finalistes_B.md`) ; `direct` est aussi gardé pour la comparaison finale, car les pistes A
et C redimensionnent en direct.

## Piste C : fine-tuning

Modèle : MobileNetV2 pré-entraîné sur ImageNet, global average pooling, `Dense(8)` softmax. Phase 1 :
backbone gelé, seule la tête apprend. Phase 2 (optionnelle) : dégel des N dernières couches du
backbone et learning rate plus faible ; les BatchNorm restent en mode inférence (`training=False`).
Lanceur : `run_c.py`. Grille : gelé (lr 1e-3, 1e-4), dégel de 10, 30, 60 couches (lr 1e-4, 1e-5).

Finalistes (`results/finalistes_C.md`), 8 configurations essayées :

| Finaliste | Accuracy test | F1 macro test |
|---|---|---|
| backbone gelé (lr 1e-3) | 99,48 % ± 0,06 | 0,9945 ± 0,0006 |
| 30 couches dégelées (lr 1e-4) | 99,36 % ± 0,15 | 0,9931 ± 0,0017 |

Moyenne ± écart-type sur les seeds 42, 43, 44 (`results/figures/test_summary.csv`). Les anciennes études de
pollution (flou de rayon 1 sur 10 à 30 % du train, masque de 40 px sur 30 à 80 %, seed 44
seulement) restent dans `results/` ; elles sont remplacées par le protocole commun.
