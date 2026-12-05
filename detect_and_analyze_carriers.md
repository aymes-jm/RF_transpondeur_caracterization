# Détection et analyse de porteuses dans un transpondeur satellite
Objectif: l'objectif de ce projet est de fournir les scripts python permettant de:

- transponder.py : simuler le contenu signal d'un transpondeur
- detect.py : détecter les supports fréquentiels des porteuses du transpondeur
- channelize.py : canaliser le signal transpondeur pour chaque porteuse détecter
- analyze.py : fournir les caractéristiques de chaque porteuse (rythme symbole, modulation, rolloff)

## Etape 1 : simulation du signal du transpondeur
Génére le script python "transponder.py" qui crée un signal complexe simulant le contenu d'un transpondeur de satellite de télécommunication.

- La durée du signal généré est paramétrable, valeur par défaut 100 ms. 
- Le transpondeur a une bande passante de 40 MHz de large.
- Il contient 3 à 20 porteuses de 100 kHz à 5 MHz de bande passante.
- Leurs supports fréquentiels doivent être disjoints.
- Les modulations des porteuses sont QPSK, OQPSK, 8PSK, 16QAM, 16APSK ou 32APSK.
- Elles sont mises en forme SRRC avec rolloff compris entre 0.05 et 0.25 par pas de 0.05 .
- Leurs SNR est tiré entre un minimum propre à la modulation et ce minimum + 5 dB :
  - QPSK et OQPSK : 2 à 7 dB ;
  - 8PSK : 6 à 11 dB ;
  - 16APSK : 10 à 15 dB ;
  - 16QAM : 12 à 17 dB ;
  - 32APSK : 15 à 20 dB.
- Le plancher de bruit du transpondeur peut présenter de 1 à 4 ondulations comprises entre 0.5 et 3 dB.

Génère le fichier "signal.bin" contenant les données IQ du signal codées en entiers signés 16 bits little endian.
Génère le fichier "signal_params.json" contenant les paramètres de simulation.
Affiche un spectre moyenné du signal généré.

## Etape 2 : détection des porteuses présentes dans le spectre
Génère le script python "detect.py" qui détecte où, fréquentiellement, se trouvent les porteuses présentes dans le signal.

- Le signal bruit IQ est récupérer dans le fichier "signal.bin".
- Ses paramètres Fs et BW sont récupérés dans le fichier "signal_params.json".

Reconstruis le spectre du signal et utilise la méthode CFAR pour identifier le support fréquentiel des porteuses.
Les paramètres à identifier sont :

- fréquence centrale,
- bande passante,
- SNR de la porteuse.

Affiche le spectre avec les informations d'identification associées à chaque porteuse trouvée et le plancher de bruit estimé.
Enregistre les caractéristiques des porteuses trouvées dans le fichier "carriers.json".

## Etape 3 : canalisation des porteuses par filtrage et décimation
Génère le script python "channelize.py" qui, à partir des données de détection contenues dans le fichier "carriers.json" réalise pour chaque porteuse le filtrage passe-bande de son support fréquentiel et la décimation appropriée pour réduire la cadence d'échantillonnage au strict nécessaire.
Pour chaque porteuse, enrichis le fichier "carriers.json" du nom du fichier des IQ de la porteuse et de la fréquence d'échantillonnage de ses IQ.

## Etape 4 : caractérisation des porteuses isolées après canalisation
Génère le script python "analyze.py" qui, pour chaque fichier IQ associé à une porteuse et prenant en compte les informations du fichier "carriers.json", mesure le rythme symbole de la porteuse, estime la modulation utilisée et le rolloff de mise en forme. Ces paramètres mesurés enrichissent le fichier "carriers.json".
La mesure du rythme symbole est réalisée à l'aide d'un cyclospectre: son pic donne la valeur de Rs.
Son sommet est interpolé paraboliquement pour trouver la fréquence précise du Rs.
La phase du pic est aussi mémorisée dans "carriers.json" en vue d'une démodulation ultérieure : en effet, la phase du pic permet de retrouver le calage temporel des instants symboles.

## Etape 5 : démodulation des symboles de chaque porteuse
Génère un script "demodulate.py" qui, grâce aux informations mesurées à l'étape précédente, fournit pour chaque porteuse les symboles synchronisés de celle-ci.
Ceci suppose une mesure de fréquence très précise et une mesure très précise de la phase initiale de la porteuse.
Enregistre les symboles de 2 manières : sous forme de complexes IQ et sous forme de chaînes de bits en précisant le codage adopté.

Pour OQPSK, la voie Q est décalée d'un demi-symbole à la génération. La
démodulation corrige la porteuse sur le signal continu avant le
prélèvement I/Q (une rotation quelconque mélange les deux voies), puis
recherche le meilleur calage temporel sur une période symbole.

## Etape 6 : synthèse spectrale et vignettes
Génère le script "summarize.py" qui produit une figure de synthèse :
spectre du transpondeur avec bandes colorées par porteuse, puis vignettes
reliées par couleur donnant Fc, Rs, rolloff, modulation et constellation.

## Etape 7 : orchestrateur
Génère le script "orchestrator.py" qui enchaîne les six étapes, tire une
graine aléatoire au démarrage, journalise chaque étape et écrit un
manifeste rejouable dans un répertoire de run isolé.

Le module `analyze.py` estime Rs par le cyclospectre de `|y|^2`, `Re(y)^2`
et `Im(y)^2`. Pour OQPSK, les raies I²/Q² sont fortes alors que celle de
l'enveloppe s'annule (décalage d'un demi-symbole) ; c'est le critère
principal de distinction QPSK/OQPSK. La raie I²/Q² peut être dédoublée par
un résidu de porteuse : le milieu des deux pics est utilisé. Pour éviter
le repliement de ces statistiques réelles, `channelize.py` échantillonne
les canaux à 2,5 fois la bande occupée.
