import pandas as pd
import numpy as np
import logging
from typing import List, Dict
from dataclasses import dataclass
from enum import Enum
import warnings
from ast import literal_eval

warnings.filterwarnings('ignore')


from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application, CommandHandler, MessageHandler, CallbackQueryHandler,
    ConversationHandler, ContextTypes, filters
)


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix

TOP_N = 10
API_TOKEN = "8489190839:AAFVACR5NLqvIc9vEu4Do0IyKYSJkRT1cdE"


class States(Enum):
    START = 0
    GENRE = 1
    DIRECTOR = 2
    SCREENWRITER = 3
    RECOMMENDATIONS = 4


@dataclass
class UserPreferences:
    user_id: int
    preferred_genres: List[str] = None
    preferred_directors: List[str] = None
    preferred_screenwriters: List[str] = None
    watched_movies: List[int] = None

    def __post_init__(self):
        if self.preferred_genres is None:
            self.preferred_genres = []
        if self.preferred_directors is None:
            self.preferred_directors = []
        if self.preferred_screenwriters is None:
            self.preferred_screenwriters = []
        if self.watched_movies is None:
            self.watched_movies = []


UserPreferencesDict = Dict[int, UserPreferences]


def load_real_movie_data():

    print(" Загружаю данные из movies.csv и credits.csv...")

    try:

        movies_df = pd.read_csv('tmdb_5000_movies.csv')
        credits_df = pd.read_csv('tmdb_5000_credits.csv')

        print(f"    Загружено {len(movies_df)} фильмов из movies.csv")
        print(f"    Загружено {len(credits_df)} записей из credits.csv")

        def safe_literal_eval(x):
            try:
                return literal_eval(x) if isinstance(x, str) else x
            except:
                return []

        movies_df['genres_parsed'] = movies_df['genres'].apply(safe_literal_eval)

        def extract_genre_names(genres_list):
            genre_names = []
            if isinstance(genres_list, list):
                for genre in genres_list:
                    if isinstance(genre, dict) and 'name' in genre:

                        genre_translations = {
                            'Action': 'Боевик',
                            'Adventure': 'Приключения',
                            'Animation': 'Мультфильм',
                            'Comedy': 'Комедия',
                            'Crime': 'Криминал',
                            'Documentary': 'Документальный',
                            'Drama': 'Драма',
                            'Family': 'Семейный',
                            'Fantasy': 'Фэнтези',
                            'History': 'История',
                            'Horror': 'Ужасы',
                            'Music': 'Музыка',
                            'Mystery': 'Детектив',
                            'Romance': 'Мелодрама',
                            'Science Fiction': 'Фантастика',
                            'TV Movie': 'Телевизионный фильм',
                            'Thriller': 'Триллер',
                            'War': 'Военный',
                            'Western': 'Вестерн'
                        }
                        genre_name = genre['name']
                        genre_name_ru = genre_translations.get(genre_name, genre_name)
                        genre_names.append(genre_name_ru)
            return genre_names

        movies_df['genres_list'] = movies_df['genres_parsed'].apply(extract_genre_names)


        credits_df['crew_parsed'] = credits_df['crew'].apply(safe_literal_eval)

        def extract_directors(crew_list):
            directors = []
            if isinstance(crew_list, list):
                for person in crew_list:
                    if isinstance(person, dict):
                        job = person.get('job', '').lower()
                        name = person.get('name', '')
                        if 'director' in job and name:
                            directors.append(name)
            return directors

        def extract_screenwriters(crew_list):
            writers = []
            if isinstance(crew_list, list):
                for person in crew_list:
                    if isinstance(person, dict):
                        job = person.get('job', '').lower()
                        name = person.get('name', '')
                        if name and any(word in job for word in ['writer', 'screenplay', 'screenwriter', 'story']):
                            if name not in writers:
                                writers.append(name)
            return writers

        credits_df['directors_list'] = credits_df['crew_parsed'].apply(extract_directors)
        credits_df['screenwriters_list'] = credits_df['crew_parsed'].apply(extract_screenwriters)


        credits_df = credits_df.rename(columns={'id': 'movie_id'})

        merged_df = pd.merge(
            movies_df,
            credits_df[['movie_id', 'directors_list', 'screenwriters_list']],
            left_on='id',
            right_on='movie_id',
            how='left'
        )


        final_df = pd.DataFrame({
            'movie_id': merged_df['id'],
            'title_en': merged_df['title'].fillna('Unknown'),
            'genres': merged_df['genres_list'].apply(lambda x: ', '.join(x) if x else ''),
            'directors': merged_df['directors_list'].apply(
                lambda x: ', '.join(x) if isinstance(x, list) and x else 'Не указаны'),
            'screenwriters': merged_df['screenwriters_list'].apply(
                lambda x: ', '.join(x) if isinstance(x, list) and x else 'Не указаны'),
            'description': merged_df['overview'].fillna('Описание отсутствует'),
            'release_year': pd.to_datetime(merged_df['release_date'], errors='coerce').dt.year,
            'rating': merged_df['vote_average'],
            'rating_count': merged_df['vote_count'],
            'popularity': merged_df['popularity']
        })


        final_df = final_df[final_df['genres'] != '']


        final_df = final_df.drop_duplicates(subset=['movie_id'])


        russian_titles = {
            'Avatar': 'Аватар',
            'The Shawshank Redemption': 'Побег из Шоушенка',
            'The Godfather': 'Крестный отец',
            'The Dark Knight': 'Темный рыцарь',
            'Pulp Fiction': 'Криминальное чтиво',
            'The Lord of the Rings: The Fellowship of the Ring': 'Властелин колец: Братство кольца',
            'Forrest Gump': 'Форрест Гамп',
            'Inception': 'Начало',
            'The Matrix': 'Матрица',
            'Schindler\'s List': 'Список Шиндлера',
            'Fight Club': 'Бойцовский клуб',
            'Goodfellas': 'Славные парни',
            'The Silence of the Lambs': 'Молчание ягнят',
            'Interstellar': 'Интерстеллар',
            'Parasite': 'Паразиты',
            'Gladiator': 'Гладиатор',
            'Django Unchained': 'Джанго освобожденный',
            'The Green Mile': 'Зеленая миля',
            'The Prestige': 'Престиж',
            'The Departed': 'Отступники'
        }

        def get_russian_title(title_en):
            for eng_title, rus_title in russian_titles.items():
                if eng_title in title_en:
                    year = final_df[final_df['title_en'] == title_en]['release_year'].iloc[0] if not final_df[
                        final_df['title_en'] == title_en].empty else '?'
                    return f"{rus_title} ({int(year) if pd.notna(year) else '?'})"
            year = final_df[final_df['title_en'] == title_en]['release_year'].iloc[0] if not final_df[
                final_df['title_en'] == title_en].empty else '?'
            return f"{title_en} ({int(year) if pd.notna(year) else '?'})"

        final_df['title'] = final_df['title_en'].apply(get_russian_title)

        print(f"    Обработано фильмов: {len(final_df)}")
        print(f"    Уникальных жанров: {len(set(', '.join(final_df['genres']).split(', ')))}")
        print(f"    Уникальных режиссеров: {len(set(', '.join(final_df['directors']).split(', ')))}")
        print(f"    Уникальных сценаристов: {len(set(', '.join(final_df['screenwriters']).split(', ')))}")
        print("\n Статистика данных:")
        print(f"   • Фильмы с режиссерами: {final_df[final_df['directors'] != 'Не указаны'].shape[0]}/{len(final_df)}")
        print(
            f"   • Фильмы со сценаристами: {final_df[final_df['screenwriters'] != 'Не указаны'].shape[0]}/{len(final_df)}")
        print(f"   • Средний рейтинг: {final_df['rating'].mean():.1f}/10")
        print(
            f"   • Годы выпуска: {int(final_df['release_year'].min()) if pd.notna(final_df['release_year'].min()) else '?'}-{int(final_df['release_year'].max()) if pd.notna(final_df['release_year'].max()) else '?'}")

        return final_df[
            ['movie_id', 'title', 'genres', 'directors', 'screenwriters', 'description', 'rating', 'popularity']]

    except FileNotFoundError as e:
        print(f" Файл не найден: {e}")
        print("   Убедитесь, что movies.csv и credits.csv находятся в той же папке.")
        return None

    except Exception as e:
        print(f" Ошибка при загрузке данных: {e}")
        import traceback
        traceback.print_exc()
        return None


def create_demo_data():
    print(" Создаю демо-данные...")

    demo_df = pd.DataFrame({
        'movie_id': list(range(1, 31)),
        'title': [
            'Аватар (2009)', 'Побег из Шоушенка (1994)', 'Крестный отец (1972)',
            'Темный рыцарь (2008)', 'Пульп Фикшн (1994)', 'Властелин колец: Братство кольца (2001)',
            'Форрест Гамп (1994)', 'Начало (2010)', 'Матрица (1999)', 'Список Шиндлера (1993)',
            'Властелин колец: Возвращение короля (2003)', 'Звездные войны: Империя наносит ответный удар (1980)',
            'Криминальное чтиво (1994)', 'Хороший, плохой, злой (1966)', 'Бойцовский клуб (1999)',
            'Властелин колец: Две крепости (2002)', 'Семь (1995)', 'Молчание ягнят (1991)',
            'Леон (1994)', 'Спасти рядового Райана (1998)', 'Жизнь прекрасна (1997)',
            'Зеленая миля (1999)', 'Интерстеллар (2014)', 'Пролетая над гнездом кукушки (1975)',
            'Харакири (1962)', 'Паразиты (2019)', 'Гладиатор (2000)', 'Американская история X (1998)',
            'Джанго освобожденный (2012)', 'Темный рыцарь: Возрождение легенды (2012)', 'Престиж (2006)'
        ],
        'genres': [
            'фантастика, приключения, боевик', 'драма', 'криминал, драма',
            'боевик, криминал, драма', 'криминал, драма', 'фэнтези, приключения, драма',
            'драма, мелодрама', 'боевик, фантастика, триллер', 'боевик, фантастика',
            'драма, биография, история', 'фэнтези, приключения, драма', 'фантастика, приключения',
            'криминал, драма', 'вестерн', 'драма',
            'фэнтези, приключения, драма', 'криминал, детектив, триллер', 'криминал, драма, триллер',
            'боевик, криминал, драма', 'военный, драма', 'комедия, драма, военный',
            'криминал, драма, фэнтези', 'фантастика, драма', 'драма',
            'драма, история', 'комедия, драма, триллер', 'боевик, драма, история',
            'криминал, драма', 'вестерн', 'боевик, криминал, драма', 'драма, триллер, фантастика'
        ],
        'directors': [
            'Джеймс Кэмерон', 'Фрэнк Дарабонт', 'Фрэнсис Форд Коппола',
            'Кристофер Нолан', 'Квентин Тарантино', 'Питер Джексон',
            'Роберт Земекис', 'Кристофер Нолан', 'Лана Вачовски',
            'Стивен Спилберг', 'Питер Джексон', 'Ирвин Кершнер',
            'Квентин Тарантино', 'Серджо Леоне', 'Дэвид Финчер',
            'Питер Джексон', 'Дэвид Финчер', 'Джонатан Демми',
            'Люк Бессон', 'Стивен Спилберг', 'Роберто Бениньи',
            'Фрэнк Дарабонт', 'Кристофер Нолан', 'Милош Форман',
            'Масаки Кобаяси', 'Пон Джун-хо', 'Ридли Скотт',
            'Тони Кэй', 'Квентин Тарантино', 'Кристофер Нолан', 'Кристофер Нолан'
        ],
        'screenwriters': [
            'Джеймс Кэмерон', 'Стивен Кинг, Фрэнк Дарабонт', 'Марио Пьюзо, Фрэнсис Форд Коппола',
            'Кристофер Нолан, Джонатан Нолан, Дэвид С. Гойер', 'Квентин Тарантино, Роджер Эвери',
            'Фрэн Уолш, Филиппа Бойенс, Питер Джексон', 'Эрик Рот, Уинстон Грум', 'Кристофер Нолан',
            'Лана Вачовски, Лилли Вачовски', 'Стивен Заиллиан', 'Фрэн Уолш, Филиппа Бойенс, Питер Джексон',
            'Ли Брэкетт, Лоуренс Кэздан, Джордж Лукас', 'Квентин Тарантино, Роджер Эвери',
            'Серджо Леоне, Адже Саволди, Лучо Фульчи', 'Джим Улс',
            'Фрэн Уолш, Филиппа Бойенс, Питер Джексон', 'Эндрю Кевин Уокер', 'Томас Харрис',
            'Люк Бессон', 'Роберт Родат', 'Роберто Бениньи, Винченцо Черами',
            'Фрэнк Дарабонт, Стивен Кинг', 'Кристофер Нолан, Джонатан Нолан', 'Лоренс Хобен, Бог Михельсон',
            'Масаки Кобаяси', 'Пон Джун-хо', 'Дэвид Францони, Джон Логан, Уильям Николсон',
            'Дэвид Маккенна', 'Квентин Тарантино', 'Кристофер Нолан, Джонатан Нолан, Дэвид С. Гойер',
            'Кристофер Нолан, Джонатан Нолан'
        ],
        'description': [
            'Фантастический эпос о путешествии на планету Пандора',
            'История дружбы и надежды в тюрьме строгого режима',
            'Эпическая сага о мафиозной семье Корлеоне',
            'Бэтмен сражается с Джокером в Готэм-сити',
            'Несколько переплетающихся историй о преступниках Лос-Анджелеса',
            'Фродо начинает свое путешествие, чтобы уничтожить Кольцо Всевластья',
            'История простого человека, ставшего свидетелем ключевых событий истории США',
            'Похитители корпоративных секретов используют технологию проникновения в сны',
            'Хакер узнает правду о реальности и присоединяется к повстанцам',
            'Немецкий бизнесмен спасает евреев во время Холокоста',
            'Фродо и Сэм приближаются к Роковой Горе, чтобы уничтожить Кольцо',
            'Повстанцы сражаются с Галактической Империей',
            'Истории двух наемных убийц, боксера и гангстера',
            'Трое бандитов ищут спрятанные деньги',
            'Разочарованный офисный работник создает подпольный бойцовский клуб',
            'Фродо и Сэм продолжают свое путешествие',
            'Два детектива охотятся за серийным убийцей',
            'Молодой агент ФБР консультируется с заключенным-каннибалом',
            'Профессиональный убийца берет под свою опеку 12-летнюю девочку',
            'Отряд солдат отправляется на поиски рядового Райана',
            'Итальянский еврей использует свое воображение, чтобы защитить сына в концлагере',
            'Надзиратель тюрьмы знакомится с заключенным, обладающим магической силой',
            'Группа исследователей путешествует через червоточину в поисках нового дома для человечества',
            'Преступник симулирует безумие, чтобы избежать тюремного срока',
            'Самурай ищет честную смерть через ритуальное самоубийство',
            'Бедная семья внедряется в жизнь богатой',
            'Римский генерал становится рабом и гладиатором, чтобы отомстить',
            'Бывший неонацист пытается предотвратить, чтобы его младший брат пошел по его стопам',
            'Освобожденный раб путешествует с охотником за головами, чтобы спасти свою жену',
            'Бэтмен возвращается, чтобы противостоять террористу Бэйну',
            'Два иллюзиониста вступают в жестокое соперничество'
        ],
        'rating': [7.2, 8.7, 8.7, 8.5, 8.3, 8.2, 8.2, 8.1, 8.0, 8.0,
                   7.9, 7.8, 7.7, 7.6, 7.5, 7.4, 7.3, 7.2, 7.1, 7.0,
                   6.9, 6.8, 6.7, 6.6, 6.5, 6.4, 6.3, 6.2, 6.1, 6.0, 8.1],
        'popularity': [150, 140, 130, 120, 110, 100, 90, 80, 70, 60,
                       50, 45, 40, 35, 30, 25, 20, 18, 16, 14,
                       12, 10, 8, 6, 5, 4, 3, 2, 1, 0.5, 85]
    })

    print(f" Создано {len(demo_df)} демо-фильмов")
    return demo_df


class MovieRecommender:
    def __init__(self, movies_df: pd.DataFrame, ratings_df: pd.DataFrame = None):
        self.movies_df = movies_df
        self.ratings_df = ratings_df
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.user_item_matrix = None
        self.all_genres = []
        self.all_directors = []
        self.all_screenwriters = []
        self._prepare_data()
        self._fit_tfidf()

    def _prepare_data(self):
        print(" Подготовка данных...")

        self.movies_df['features'] = (
                self.movies_df['genres'].fillna('') + ' ' +
                self.movies_df['directors'].fillna('') + ' ' +
                self.movies_df['screenwriters'].fillna('') + ' ' +
                self.movies_df['description'].fillna('')
        )

        self.all_genres = self._extract_unique_items(self.movies_df['genres'])
        self.all_directors = self._extract_unique_items(self.movies_df['directors'])
        self.all_screenwriters = self._extract_unique_items(self.movies_df['screenwriters'])

        print(f"✅ Найдено {len(self.all_genres)} жанров")
        print(f"✅ Найдено {len(self.all_directors)} режиссеров")
        print(f"✅ Найдено {len(self.all_screenwriters)} сценаристов")

    def _extract_unique_items(self, series: pd.Series) -> List[str]:
        items = set()
        for item_str in series.dropna():
            if isinstance(item_str, str):
                for item in item_str.split(','):
                    item_clean = item.strip()
                    if item_clean:
                        items.add(item_clean)
        return sorted(list(items))

    def get_directors_by_letter(self, letter: str, limit_per_letter: int = 5):
        directors_by_letter = []
        for director in self.all_directors:
            if director and len(director) > 0:
                first_char = director[0].upper()
                if first_char == letter.upper():
                    directors_by_letter.append(director)
            if len(directors_by_letter) >= limit_per_letter:
                break
        return directors_by_letter

    def get_screenwriters_by_letter(self, letter: str, limit_per_letter: int = 5):
        writers_by_letter = []
        for writer in self.all_screenwriters:
            if writer and len(writer) > 0:
                first_char = writer[0].upper()
                if first_char == letter.upper():
                    writers_by_letter.append(writer)
            if len(writers_by_letter) >= limit_per_letter:
                break
        return writers_by_letter

    def get_all_directors_grouped(self, limit_per_letter: int = 5):

        grouped = {}
        alphabet = 'АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯABCDEFGHIJKLMNOPQRSTUVWXYZ'

        for letter in alphabet:
            directors = self.get_directors_by_letter(letter, limit_per_letter)
            if directors:
                grouped[letter] = directors

        return grouped

    def get_all_screenwriters_grouped(self, limit_per_letter: int = 5):

        grouped = {}
        alphabet = 'АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯABCDEFGHIJKLMNOPQRSTUVWXYZ'

        for letter in alphabet:
            writers = self.get_screenwriters_by_letter(letter, limit_per_letter)
            if writers:
                grouped[letter] = writers

        return grouped

    def _fit_tfidf(self):
        self.tfidf_vectorizer = TfidfVectorizer(
            stop_words=['и', 'в', 'на', 'с', 'по', 'для', 'о', 'от', 'до', 'за'],
            max_features=1000
        )
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.movies_df['features'])

    def get_content_based_recommendations(self, preferences: UserPreferences, top_n: int = TOP_N) -> pd.DataFrame:
        if not any(
                [preferences.preferred_genres, preferences.preferred_directors, preferences.preferred_screenwriters]):
            return self.movies_df.sample(min(top_n, len(self.movies_df)))

        query = ' '.join(preferences.preferred_genres) + ' ' + \
                ' '.join(preferences.preferred_directors) + ' ' + \
                ' '.join(preferences.preferred_screenwriters)

        query_vector = self.tfidf_vectorizer.transform([query])
        cosine_sim = cosine_similarity(query_vector, self.tfidf_matrix)
        sim_scores = list(enumerate(cosine_sim[0]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        valid_scores = []
        for idx, score in sim_scores:
            movie_id = self.movies_df.iloc[idx]['movie_id']
            if movie_id not in preferences.watched_movies:
                valid_scores.append((idx, score))

        top_count = min(top_n, len(valid_scores))
        top_indices = [idx for idx, _ in valid_scores[:top_count]]
        result = self.movies_df.iloc[top_indices].copy()
        result['similarity_score'] = [score for _, score in valid_scores[:top_count]]

        if len(result) < top_n:
            remaining = top_n - len(result)
            unwatched = self.movies_df[
                ~self.movies_df['movie_id'].isin(preferences.watched_movies + result['movie_id'].tolist())
            ]
            if len(unwatched) > 0:
                additional = unwatched.sample(min(remaining, len(unwatched)))
                additional['similarity_score'] = 0.0
                result = pd.concat([result, additional], ignore_index=True)

        return result.head(top_n)

    def get_collaborative_recommendations(self, user_id: int, top_n: int = TOP_N) -> pd.DataFrame:
        if self.ratings_df is None or len(self.ratings_df) == 0:
            return pd.DataFrame()

        self.user_item_matrix = self.ratings_df.pivot(
            index='user_id',
            columns='movie_id',
            values='rating'
        ).fillna(0)

        if user_id not in self.user_item_matrix.index:
            return pd.DataFrame()

        sparse_matrix = csr_matrix(self.user_item_matrix.values)
        n_components = min(5, sparse_matrix.shape[1])
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        matrix_reduced = svd.fit_transform(sparse_matrix)

        user_idx = self.user_item_matrix.index.get_loc(user_id)
        user_similarity = cosine_similarity([matrix_reduced[user_idx]], matrix_reduced)[0]
        similar_users_idx = np.argsort(user_similarity)[::-1][1:6]

        recommended_movies = set()
        for sim_idx in similar_users_idx:
            sim_user_id = self.user_item_matrix.index[sim_idx]
            user_ratings = self.ratings_df[self.ratings_df['user_id'] == sim_user_id]
            liked_movies = user_ratings[user_ratings['rating'] >= 4]['movie_id'].tolist()
            recommended_movies.update(liked_movies)

        if recommended_movies:
            recommendations = self.movies_df[self.movies_df['movie_id'].isin(recommended_movies)]
            recommendations = recommendations.head(top_n)
            recommendations['collab_score'] = 0.8
            return recommendations

        return pd.DataFrame()

    def get_hybrid_recommendations(self, preferences: UserPreferences, user_id: int = None) -> pd.DataFrame:
        content_recs = self.get_content_based_recommendations(preferences, TOP_N)
        collab_recs = pd.DataFrame()

        if user_id is not None and self.ratings_df is not None:
            collab_recs = self.get_collaborative_recommendations(user_id, TOP_N)

        if content_recs.empty and collab_recs.empty:
            return self.movies_df.sample(min(TOP_N, len(self.movies_df)))
        elif collab_recs.empty:
            return content_recs
        elif content_recs.empty:
            return collab_recs
        else:
            combined = pd.concat([content_recs, collab_recs], ignore_index=True)
            combined = combined.drop_duplicates(subset=['movie_id'])
            combined['combined_score'] = combined.get('similarity_score', 0) * 0.7 + \
                                         combined.get('collab_score', 0) * 0.3
            combined = combined.sort_values('combined_score', ascending=False)
            return combined.head(TOP_N)


class NagisaBot:
    def __init__(self, token: str, recommender: MovieRecommender):
        self.token = token
        self.recommender = recommender
        self.user_data: UserPreferencesDict = {}
        self.application = Application.builder().token(token).build()
        self._setup_handlers()

    def _setup_handlers(self):
        conv_handler = ConversationHandler(
            entry_points=[CommandHandler('start', self.start_command)],
            states={
                States.GENRE: [
                    CallbackQueryHandler(self.genre_callback, pattern='^genre_'),
                    CallbackQueryHandler(self.skip_genre, pattern='^skip_genre$')
                ],
                States.DIRECTOR: [
                    CallbackQueryHandler(self.director_callback, pattern='^director_'),
                    CallbackQueryHandler(self.skip_director, pattern='^skip_director$'),
                    CallbackQueryHandler(self.director_callback, pattern='^director_page_'),
                    CallbackQueryHandler(self.director_callback, pattern='^back_to_genres$')
                ],
                States.SCREENWRITER: [
                    CallbackQueryHandler(self.screenwriter_callback, pattern='^screenwriter_'),
                    CallbackQueryHandler(self.skip_screenwriter, pattern='^skip_screenwriter$'),
                    CallbackQueryHandler(self.screenwriter_callback, pattern='^screenwriter_page_'),
                    CallbackQueryHandler(self.screenwriter_callback, pattern='^back_to_directors$')
                ],
                States.RECOMMENDATIONS: [
                    CallbackQueryHandler(self.recommendation_callback, pattern='^recommendation_'),
                    CommandHandler('recommend', self.get_recommendations),
                    CommandHandler('watched', self.mark_watched)
                ]
            },
            fallbacks=[CommandHandler('cancel', self.cancel_command)],
            allow_reentry=True
        )

        self.application.add_handler(conv_handler)
        self.application.add_handler(CommandHandler('help', self.help_command))
        self.application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_message))

    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
        user_id = update.effective_user.id
        user_name = update.effective_user.first_name

        if user_id not in self.user_data:
            self.user_data[user_id] = UserPreferences(user_id=user_id)

        welcome_text = (
            f"🎬 Привет, {user_name}! Я Nagisa — ваш персональный советчик фильмов.\n\n"
            "Я помогу вам найти что-то интересное для просмотра. Для этого мне нужно узнать ваши предпочтения.\n"
            "Давайте начнем с небольшой анкеты!"
        )
        await update.message.reply_text(welcome_text)
        return await self.ask_genres(update, context)

    async def ask_genres(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
        genres = self.recommender.all_genres
        keyboard = []
        row = []

        for i, genre in enumerate(genres[:15]):
            row.append(InlineKeyboardButton(genre, callback_data=f'genre_{genre}'))
            if len(row) == 3 or i == len(genres[:15]) - 1:
                keyboard.append(row)
                row = []

        keyboard.append([
            InlineKeyboardButton("Пропустить", callback_data='skip_genre'),
            InlineKeyboardButton("Завершить выбор", callback_data='genre_done')
        ])

        reply_markup = InlineKeyboardMarkup(keyboard)

        if update.message:
            await update.message.reply_text(
                "🎭 **Выберите ваши любимые жанры** (можно несколько):\n"
                "Нажмите на жанры, которые вам нравятся.",
                reply_markup=reply_markup,
                parse_mode='Markdown'
            )
        elif update.callback_query:
            await update.callback_query.message.reply_text(
                "🎭 **Выберите ваши любимые жанры** (можно несколько):\n"
                "Нажмите на жанры, которые вам нравятся.",
                reply_markup=reply_markup,
                parse_mode='Markdown'
            )

        return States.GENRE

    async def genre_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
        query = update.callback_query
        await query.answer()

        user_id = query.from_user.id
        data = query.data

        if data == 'genre_done':
            context.user_data['from_genres'] = True
            return await self.ask_directors(update, context)

        genre = data.replace('genre_', '')

        if genre in self.user_data[user_id].preferred_genres:
            self.user_data[user_id].preferred_genres.remove(genre)
            await query.edit_message_text(
                text=f"❌ Удален жанр: {genre}\n"
                     f"Выбранные жанры: {', '.join(self.user_data[user_id].preferred_genres) or 'нет'}"
            )
        else:
            self.user_data[user_id].preferred_genres.append(genre)
            await query.edit_message_text(
                text=f"✅ Добавлен жанр: {genre}\n"
                     f"Выбранные жанры: {', '.join(self.user_data[user_id].preferred_genres)}"
            )

        return await self.ask_genres(update, context)

    async def skip_genre(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
        await update.callback_query.answer()
        await update.callback_query.edit_message_text("Пропущено: выбор жанров")
        context.user_data['from_genres'] = True
        return await self.ask_directors(update, context)

    async def ask_directors(self, update: Update, context: ContextTypes.DEFAULT_TYPE, page: str = 'А') -> int:
        user_id = update.callback_query.from_user.id

        directors_grouped = self.recommender.get_all_directors_grouped(limit_per_letter=5)

        if not directors_grouped:
            await update.callback_query.message.reply_text(
                "📝 Информация о режиссерах временно недоступна. Пропускаем этот шаг."
            )
            return await self.ask_screenwriters(update, context)

        available_letters = list(directors_grouped.keys())
        current_letter = page if page in available_letters else available_letters[0]
        current_directors = directors_grouped[current_letter]

        keyboard = []

        for director in current_directors:
            is_selected = False
            if user_id in self.user_data:
                is_selected = director in self.user_data[user_id].preferred_directors

            emoji = "✅ " if is_selected else ""
            button_text = f"{emoji}{director[:20]}" + ("..." if len(director) > 20 else "")

            keyboard.append([InlineKeyboardButton(
                button_text,
                callback_data=f'director_{director}'
            )])

        pagination_row = []
        current_index = available_letters.index(current_letter)
        start_idx = max(0, current_index - 2)
        end_idx = min(len(available_letters), current_index + 3)

        for i in range(start_idx, end_idx):
            letter = available_letters[i]
            is_current = (letter == current_letter)
            button_text = f"•{letter}•" if is_current else letter

            pagination_row.append(InlineKeyboardButton(
                button_text,
                callback_data=f'director_page_{letter}'
            ))

        if pagination_row:
            keyboard.append(pagination_row)

        control_buttons = []
        if context.user_data.get('from_genres', False):
            control_buttons.append(InlineKeyboardButton("◀️ Назад", callback_data='back_to_genres'))

        control_buttons.append(InlineKeyboardButton("Пропустить", callback_data='skip_director'))
        control_buttons.append(InlineKeyboardButton("Далее ▶️", callback_data='director_done'))

        keyboard.append(control_buttons)

        reply_markup = InlineKeyboardMarkup(keyboard)

        selected_text = ""
        if user_id in self.user_data and self.user_data[user_id].preferred_directors:
            selected = self.user_data[user_id].preferred_directors
            selected_count = len(selected)
            selected_text = f"\n\n✅ Выбрано режиссеров: {selected_count}"
            if selected_count > 0:
                selected_text += f" ({', '.join(selected[:3])}"
                if selected_count > 3:
                    selected_text += f" и ещё {selected_count - 3}"
                selected_text += ")"

        total_directors = len(self.recommender.all_directors)

        await update.callback_query.message.reply_text(
            f"🎥 **Выберите ваших любимых режиссеров** (можно несколько):{selected_text}\n\n"
            f"📋 Буква: **{current_letter}**\n"
            f"👨‍💼 Всего режиссеров в базе: {total_directors}\n"
            f"🔤 Используйте кнопки букв для навигации",
            reply_markup=reply_markup,
            parse_mode='Markdown'
        )

        context.user_data['current_director_letter'] = current_letter
        return States.DIRECTOR

    async def director_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
        query = update.callback_query
        await query.answer()

        user_id = query.from_user.id
        data = query.data

        if data == 'back_to_genres':
            return await self.ask_genres(update, context)

        if data.startswith('director_page_'):
            page_letter = data.replace('director_page_', '')
            return await self.ask_directors(update, context, page=page_letter)

        if data == 'director_done':
            return await self.ask_screenwriters(update, context)

        if data == 'skip_director':
            await update.callback_query.answer()
            await update.callback_query.edit_message_text("Пропущено: выбор режиссеров")
            return await self.ask_screenwriters(update, context)

        director = data.replace('director_', '')

        if user_id not in self.user_data:
            self.user_data[user_id] = UserPreferences(user_id=user_id)

        current_letter = context.user_data.get('current_director_letter', 'А')

        if director in self.user_data[user_id].preferred_directors:
            self.user_data[user_id].preferred_directors.remove(director)
            await query.answer(f"❌ Удален: {director}")
        else:
            self.user_data[user_id].preferred_directors.append(director)
            await query.answer(f"✅ Добавлен: {director}")

        return await self.ask_directors(update, context, page=current_letter)

    async def skip_director(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
        await update.callback_query.answer()
        await update.callback_query.edit_message_text("Пропущено: выбор режиссеров")
        return await self.ask_screenwriters(update, context)

    async def ask_screenwriters(self, update: Update, context: ContextTypes.DEFAULT_TYPE, page: str = 'А') -> int:
        user_id = update.callback_query.from_user.id

        writers_grouped = self.recommender.get_all_screenwriters_grouped(limit_per_letter=5)

        if not writers_grouped:
            await update.callback_query.message.reply_text(
                "📝 Информация о сценаристах временно недоступна. Пропускаем этот шаг."
            )
            return await self.show_recommendations(update, context)

        available_letters = list(writers_grouped.keys())
        current_letter = page if page in available_letters else available_letters[0]
        current_writers = writers_grouped[current_letter]

        keyboard = []

        for writer in current_writers:
            is_selected = False
            if user_id in self.user_data:
                is_selected = writer in self.user_data[user_id].preferred_screenwriters

            emoji = "✅ " if is_selected else ""
            button_text = f"{emoji}{writer[:20]}" + ("..." if len(writer) > 20 else "")

            keyboard.append([InlineKeyboardButton(
                button_text,
                callback_data=f'screenwriter_{writer}'
            )])

        pagination_row = []
        current_index = available_letters.index(current_letter)
        start_idx = max(0, current_index - 2)
        end_idx = min(len(available_letters), current_index + 3)

        for i in range(start_idx, end_idx):
            letter = available_letters[i]
            is_current = (letter == current_letter)
            button_text = f"•{letter}•" if is_current else letter

            pagination_row.append(InlineKeyboardButton(
                button_text,
                callback_data=f'screenwriter_page_{letter}'
            ))

        if pagination_row:
            keyboard.append(pagination_row)

        control_buttons = []
        control_buttons.append(InlineKeyboardButton("◀️ Назад", callback_data='back_to_directors'))
        control_buttons.append(InlineKeyboardButton("Пропустить", callback_data='skip_screenwriter'))
        control_buttons.append(InlineKeyboardButton("Готово ✅", callback_data='screenwriter_done'))

        keyboard.append(control_buttons)

        reply_markup = InlineKeyboardMarkup(keyboard)

        selected_text = ""
        if user_id in self.user_data and self.user_data[user_id].preferred_screenwriters:
            selected = self.user_data[user_id].preferred_screenwriters
            selected_count = len(selected)
            selected_text = f"\n\n✅ Выбрано сценаристов: {selected_count}"
            if selected_count > 0:
                selected_text += f" ({', '.join(selected[:3])}"
                if selected_count > 3:
                    selected_text += f" и ещё {selected_count - 3}"
                selected_text += ")"

        total_writers = len(self.recommender.all_screenwriters)

        await update.callback_query.message.reply_text(
            f"📝 **Выберите ваших любимых сценаристов** (можно несколько):{selected_text}\n\n"
            f"📋 Буква: **{current_letter}**\n"
            f"✍️ Всего сценаристов в базе: {total_writers}\n"
            f"🔤 Используйте кнопки букв для навигации",
            reply_markup=reply_markup,
            parse_mode='Markdown'
        )

        context.user_data['current_screenwriter_letter'] = current_letter
        return States.SCREENWRITER

    async def screenwriter_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
        query = update.callback_query
        await query.answer()

        user_id = query.from_user.id
        data = query.data

        if data == 'back_to_directors':
            return await self.ask_directors(update, context)

        if data.startswith('screenwriter_page_'):
            page_letter = data.replace('screenwriter_page_', '')
            return await self.ask_screenwriters(update, context, page=page_letter)

        if data == 'screenwriter_done':
            return await self.show_recommendations(update, context)

        if data == 'skip_screenwriter':
            await update.callback_query.answer()
            await update.callback_query.edit_message_text("Пропущено: выбор сценаристов")
            return await self.show_recommendations(update, context)

        screenwriter = data.replace('screenwriter_', '')

        if user_id not in self.user_data:
            self.user_data[user_id] = UserPreferences(user_id=user_id)

        current_letter = context.user_data.get('current_screenwriter_letter', 'А')

        if screenwriter in self.user_data[user_id].preferred_screenwriters:
            self.user_data[user_id].preferred_screenwriters.remove(screenwriter)
            await query.answer(f"❌ Удален: {screenwriter}")
        else:
            self.user_data[user_id].preferred_screenwriters.append(screenwriter)
            await query.answer(f"✅ Добавлен: {screenwriter}")

        return await self.ask_screenwriters(update, context, page=current_letter)

    async def skip_screenwriter(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
        await update.callback_query.answer()
        await update.callback_query.edit_message_text("Пропущено: выбор сценаристов")
        return await self.show_recommendations(update, context)

    async def show_recommendations(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
        user_id = update.callback_query.from_user.id if update.callback_query else update.effective_user.id
        preferences = self.user_data[user_id]

        prefs_text = "🎯 **Ваши предпочтения:**\n"
        if preferences.preferred_genres:
            prefs_text += f"• Жанры: {', '.join(preferences.preferred_genres)}\n"
        if preferences.preferred_directors:
            prefs_text += f"• Режиссеры: {', '.join(preferences.preferred_directors)}\n"
        if preferences.preferred_screenwriters:
            prefs_text += f"• Сценаристы: {', '.join(preferences.preferred_screenwriters)}\n"

        await update.callback_query.message.reply_text(
            prefs_text + "\n🔍 Ищу подходящие фильмы для вас...",
            parse_mode='Markdown'
        )

        recommendations = self.recommender.get_hybrid_recommendations(preferences, user_id)

        if recommendations.empty:
            await update.callback_query.message.reply_text(
                "😔 К сожалению, не удалось найти подходящих рекомендаций.\n"
                "Попробуйте расширить свои предпочтения с помощью команды /start"
            )
            return ConversationHandler.END

        recommendations_text = "🎬 **Ваши персональные рекомендации:**\n\n"
        for i, (_, row) in enumerate(recommendations.iterrows(), 1):
            title = row.get('title', 'Без названия')
            genres = row.get('genres', 'Не указаны')
            directors = row.get('directors', 'Не указаны')
            rating = row.get('rating', '?')

            recommendations_text += f"{i}. **{title}**\n"
            recommendations_text += f"   ⭐ Рейтинг: {rating}/10\n"
            recommendations_text += f"   🎭 {genres}\n"
            recommendations_text += f"   🎥 Режиссер: {directors[:50]}\n\n"

        context.user_data['current_recommendations'] = recommendations['movie_id'].tolist()

        keyboard = [
            [
                InlineKeyboardButton("🔄 Новые рекомендации", callback_data='recommendation_new'),
                InlineKeyboardButton("✅ Отметить просмотренное", callback_data='recommendation_watched')
            ],
            [
                InlineKeyboardButton("📋 Начать заново", callback_data='recommendation_restart'),
                InlineKeyboardButton("🚪 Завершить", callback_data='recommendation_exit')
            ]
        ]

        reply_markup = InlineKeyboardMarkup(keyboard)

        await update.callback_query.message.reply_text(
            recommendations_text +
            "Используйте кнопки ниже для управления рекомендациями:",
            reply_markup=reply_markup,
            parse_mode='Markdown'
        )
        return States.RECOMMENDATIONS

    async def recommendation_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
        query = update.callback_query
        await query.answer()

        data = query.data
        user_id = query.from_user.id

        if data == 'recommendation_new':
            await query.message.reply_text("🔄 Генерирую новые рекомендации...")
            preferences = self.user_data[user_id]
            recommendations = self.recommender.get_hybrid_recommendations(preferences, user_id)

            if not recommendations.empty:
                context.user_data['current_recommendations'] = recommendations['movie_id'].tolist()
                new_text = "🎬 **Новые рекомендации:**\n\n"
                for i, (_, row) in enumerate(recommendations.iterrows(), 1):
                    new_text += f"{i}. **{row['title']}**\n"
                    new_text += f"   ⭐ {row.get('rating', '?')}/10\n"
                    new_text += f"   🎭 {row.get('genres', '')}\n"
                await query.message.reply_text(new_text, parse_mode='Markdown')

        elif data == 'recommendation_watched':
            if 'current_recommendations' in context.user_data:
                movie_ids = context.user_data['current_recommendations']
                movies = self.recommender.movies_df[self.recommender.movies_df['movie_id'].isin(movie_ids)]
                keyboard = []

                for _, movie in movies.iterrows():
                    button_text = f"✅ {movie['title'][:30]}"
                    callback_data = f"watched_{movie['movie_id']}"
                    keyboard.append([InlineKeyboardButton(button_text, callback_data=callback_data)])

                keyboard.append([InlineKeyboardButton("Готово", callback_data='watched_done')])
                reply_markup = InlineKeyboardMarkup(keyboard)

                await query.message.reply_text(
                    "Отметьте просмотренные фильмы:",
                    reply_markup=reply_markup
                )

        elif data.startswith('watched_'):
            movie_id = int(data.replace('watched_', ''))
            if user_id in self.user_data:
                if movie_id not in self.user_data[user_id].watched_movies:
                    self.user_data[user_id].watched_movies.append(movie_id)
                    await query.answer(f"Фильм добавлен в просмотренные!")
                else:
                    await query.answer("Этот фильм уже отмечен как просмотренный")

        elif data == 'watched_done':
            await query.message.reply_text("✅ Ваши предпочтения обновлены!")
            return await self.show_recommendations(update, context)

        elif data == 'recommendation_restart':
            await query.message.reply_text("Начинаем заново...")
            return await self.start_command(update, context)

        elif data == 'recommendation_exit':
            await query.message.reply_text(
                "Спасибо за использование Nagisa! 🎬\n"
                "Когда захотите новых рекомендаций — просто напишите /start"
            )
            return ConversationHandler.END

        return States.RECOMMENDATIONS

    async def get_recommendations(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user_id = update.effective_user.id

        if user_id not in self.user_data:
            await update.message.reply_text(
                "Сначала пройдите анкетирование с помощью команды /start"
            )
            return

        await update.message.reply_text("🔍 Ищу новые рекомендации для вас...")
        return await self.show_recommendations(update, context)

    async def mark_watched(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user_id = update.effective_user.id
        if user_id not in self.user_data:
            await update.message.reply_text("Сначала используйте /start")
            return

        if 'current_recommendations' not in context.user_data:
            await update.message.reply_text("Сначала получите рекомендации с помощью /recommend")
            return

        return await self.recommendation_callback(update, context)

    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        help_text = (
            "🎬 **Nagisa - Персональный советчик фильмов**\n\n"
            "Доступные команды:\n"
            "/start - Начать анкетирование и получить рекомендации\n"
            "/recommend - Получить новые рекомендации\n"
            "/watched - Отметить просмотренные фильмы\n"
            "/help - Показать это сообщение\n\n"
            "Бот будет задавать вопросы о ваших предпочтениях и на основе "
            "них рекомендовать фильмы и сериалы."
        )
        await update.message.reply_text(help_text, parse_mode='Markdown')

    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text(
            "Я понимаю только команды. Используйте /start для начала работы."
        )

    async def cancel_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
        await update.message.reply_text(
            "Работа бота прервана. Используйте /start для начала заново."
        )
        return ConversationHandler.END

    def run(self):
        self.application.run_polling()


def main():
    print(" ЗАПУСК БОТА NAGISA")
    print("=" * 60)
    print(" Пробую загрузить данные из ваших датасетов...")


    try:
        movies_df = load_real_movie_data()
        if movies_df is None or len(movies_df) < 100:
            print("⚠  Не удалось загрузить достаточное количество данных из датасетов.")
            print(" Использую демо-данные...")
            movies_df = create_demo_data()
        else:
            print(" Успешно загружены реальные данные из датасетов!")
    except Exception as e:
        print(f" Ошибка: {e}")
        print(" Использую демо-данные...")
        movies_df = create_demo_data()

    print(f"\n ЗАГРУЖЕНО ФИЛЬМОВ: {len(movies_df)}")
    print(f" ЖАНРОВ: {len(set(', '.join(movies_df['genres']).split(', ')))}")
    print(f" РЕЖИССЕРОВ: {len(set(', '.join(movies_df['directors']).split(', ')))}")
    print(f" СЦЕНАРИСТОВ: {len(set(', '.join(movies_df['screenwriters']).split(', ')))}")


    print("\n ПРИМЕРЫ ФИЛЬМОВ В БАЗЕ:")
    sample_movies = movies_df.head(3)
    for i, (_, movie) in enumerate(sample_movies.iterrows(), 1):
        print(f"   {i}. {movie['title']}")
        print(f"       {movie['genres'][:50]}...")
        if movie['directors'] != 'Не указаны':
            print(f"       Режиссер: {movie['directors'][:40]}...")
        print()


    print(" Инициализирую рекомендательную систему...")
    recommender = MovieRecommender(movies_df)


    print("\n Создаю Telegram бота...")
    bot = NagisaBot(API_TOKEN, recommender)

    print("=" * 60)
    print(" БОТ УСПЕШНО ЗАПУЩЕН!")
    print("=" * 60)



    bot.run()


if __name__ == "__main__":
    main()