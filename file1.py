import sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import matplotlib.pylab as plt
from sklearn.model_selection import GridSearchCV
import pandas
from nba_api.stats.endpoints import playergamelog
from nba_api.stats.static import players

player_dict = players.find_players_by_full_name("Stephen Curry")

if player_dict:
    player_id = player_dict[0]['id']
    print(f"Found Player ID: {player_id}")

gamelog = playergamelog.PlayerGameLog(player_id=player_id, season='2024')
df_gamelog = gamelog.get_data_frames()[0]

print("Steph's Game Log Head:")
print(df_gamelog[['GAME_DATE', 'MATCHUP', 'PTS']].head())

pipe = Pipeline([
("scale", StandardScaler()),
("model", )
])

mod = GradientBoostingRegressor
