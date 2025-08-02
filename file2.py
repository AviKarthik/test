import pandas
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
from nba_api.stats.endpoints import playergamelog
from nba_api.stats.static import players

headers = {
    'Host': 'stats.nba.com',
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:72.0) Gecko/20100101 Firefox/72.0',
    'Accept': 'application/json, text/plain, */*',
    'Accept-Language': 'en-US,en;q=0.5',
    'Accept-Encoding': 'gzip, deflate, br',
    'x-nba-stats-origin': 'stats',
    'x-nba-stats-token': 'true',
    'Connection': 'keep-alive',
    'Referer': 'https://stats.nba.com/',
    'Pragma': 'no-cache',
    'Cache-Control': 'no-cache',
}

player_dict = players.find_players_by_full_name("Stephen Curry")
if player_dict:
    player_id = player_dict[0]['id']
    print(f"Found Player ID: {player_id}")

    try:
        gamelog = playergamelog.PlayerGameLog(
            player_id=player_id,
            season='2021',
            headers=headers,
            timeout=30
        )

        # Convert the data to a pandas DataFrame
        df_gamelog = gamelog.get_data_frames()[0]

        if df_gamelog.empty:
            print("empty dataframe")
        else:
            print("Data fetched.")
            print("Steph's Game Log Head (2021-22 Season):")
            print(df_gamelog[['GAME_DATE', 'MATCHUP', 'PTS']].head())

    except Exception as e:
        print(f"An error occurred: {e}")


pipe = Pipeline([
    ("scale", StandardScaler()),
    ("model",  GradientBoostingRegressor())
])

mod = GradientBoostingRegressor

