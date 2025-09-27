# Training POC

## Ziel
Erstes Training mit den ersten 6 annotierten Videos. Einfach um zu sehen, ob es grundsätzlich funktioniert. 

## Ergebnisse
file:///C:/Users/gauth/Downloads/training_results_visualization.html 


## Virtual Environment Setup

### Neue virtuelle Umgebung erstellen
```powershell
python -m venv training_poc_env
```

### Aktivieren
```powershell
.\training_poc_env\Scripts\Activate.ps1
```

### Deaktivieren
```powershell
deactivate
```

### Requirements verwalten
```powershell
# Exportieren
pip freeze > requirements.txt

# Installieren
pip install -r requirements.txt
```