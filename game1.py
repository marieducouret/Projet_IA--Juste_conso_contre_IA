import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

path="cars_converted2.csv"
cars = pd.read_csv("cars_converted2.csv")

VARIABLES = ["poids", "horsepower", "cylinders"]
TARGET = "conso_100km"

def train_ai(path="cars_converted2.csv"):
    X = cars[VARIABLES]
    y = cars[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    modele=LinearRegression()
    modele.fit(X_train, y_train)

    test=cars.loc[X_test.index]
    return(modele, test)

def read_proposition(text):
    try:
        proposition=float(text.replace(",","."))
    except ValueError:
        return None
    
    if proposition > 0:
        return proposition
    return None

def compare(proposition_player, proposition_ai, real_value):
    ecart_player = abs(proposition_player-real_value)
    ecart_ai = abs(proposition_ai-real_value)
    if ecart_player < ecart_ai :
        return "Humain qui gagne !"
    elif ecart_player > ecart_ai :
        return "IA qui gagne !"
    else:
        return "Draw"
    
def play_game(modele, test, nb_rounds=5):
    cars=test.sample(nb_rounds)
    score_player=0
    score_ai=0
    erreur_player=[]
    erreur_ai=[]
    
    for i, (_, car) in enumerate(cars.iterrows(), start=1):
         print("Manche", i, ":", car['car_name'], "(", car['model_year'], ") -", car['poids'], "kg,", car['horsepower'], "ch,", car['cylinders'], "cm3")
         
         proposition = None
         while proposition is None:
             proposition = read_proposition(input("Estimation de consommation en L/km"))
                
         X_car = pd.DataFrame([car[VARIABLES]]).astype(float)
         prediction_ai = modele.predict(X_car)[0]
         real = car [TARGET]
        
         winner = compare(proposition, prediction_ai, real)
         if winner == "Humain qui gagne !":
            score_player += 1
         elif winner == "IA qui gagne !":
            score_ai += 1   
                
         erreur_player.append(abs(proposition-real))
         erreur_ai.append(abs(prediction_ai-real))
        
         print("  Vraie conso :", real, "| Vous :", proposition, "| IA :", round(prediction_ai, 1), "-> gagnant :", winner)
         print("  Score : vous", score_player, "-", score_ai, "IA")
    
    print("Partie terminée !")
    print("Votre erreur moyenne :", round(sum(erreur_player) / len(erreur_player), 2), "L/100 km")
    print("Erreur moyenne de l'IA :", round(sum(erreur_ai) / len(erreur_ai), 2), "L/100 km")

if __name__ == "__main__":
    modele, test = train_ai()
    play_game(modele, test)        