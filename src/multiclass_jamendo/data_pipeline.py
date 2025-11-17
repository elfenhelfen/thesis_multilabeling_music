import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tqdm import tqdm

def create_path_list(path_melspecs):
    '''laufe durch den Ordner mit den Mel-Spectrogrammen und erstelle Liste mit Dateipfaden und IDs'''
    path_list = []
    for root, dirs, files in os.walk(path_melspecs):
        for file in files:
            file_path = os.path.join(root, file)
            filename = file[:-4]
            if len(filename) < 7:
                filename = filename.zfill(7)
            tuple = (filename, file_path)
            path_list.append(tuple)
    path_list = np.array(path_list)
    return path_list

def load_tsv(file_path):
    '''Lädt die TSV-Datei und splittet die erste Spalte'''
    df = pd.read_csv(file_path, sep=",")
    df = df.iloc[:, 0].str.split("\t", expand=True)
    df.columns = range(len(df.columns))
    return df

def analyze_column(df, col_idx):
    '''Berechne Durchschnitt, Min und Max für eine bestimmte Spalte'''
    col = df[col_idx].astype(float)
    return {
        'mean': col.mean(),
        'min': col.min(),
        'max': col.max()
    }

def clean_df(df):
    '''Bereinigt den DataFrame und benennt Spalten um'''
    df = df.drop(df.columns[1:5], axis=1)
    df.columns = range(len(df.columns))
    num_columns = df.shape[1] - 1
    column_names = ['ID'] + [f'tag_{j + 1}' for j in range(num_columns)]
    df.columns = column_names
    df['ID'] = df['ID'].str[6:]
    return df

def add_path_to_df(df, path_list):
    ''' füge die Pfade aus der Pfadliste zu der df als spalte hinzu'''
    id_to_path_dict = dict(path_list)

    col_pfad = df['ID'].apply(lambda x: id_to_path_dict.get(x, None))
    df.insert(loc=1, column='Pfad', value=col_pfad)

    return df

def tag_spalte(df):
    # Alle Tag-Spalten in eine einzige Liste umwandeln (und None-Werte entfernen)
    df['tags'] = df.iloc[:, 2:].values.tolist()  # Nimmt alle Tag-Spalten
    df['tags'] = df['tags'].apply(lambda x: list(filter(None, x))) # Entfernt None-Werte
    df.drop(columns=[col for col in df.columns if col not in ['ID', 'Pfad', 'tags']], inplace=True) # nur important bitches behalten
    return df

def get_list_of_all_tags(path):
    '''Erstelle Liste mit den 50 Tags'''
    with open(path, "r") as file:
        labels = [line.strip() for line in file]  # Entfernt Leerzeichen und Zeilenumbrüche
    return labels

def encode_tags(df, tag_list):
    '''the column of the tags will be encoded, based on the tag_list (its a mulitlabel binary vector)'''
    mlb = MultiLabelBinarizer(classes=tag_list)
    encoded = mlb.fit_transform(df['tags'])
    df_new = pd.DataFrame({
        'ID': df['ID'],
        'Pfad': df['Pfad'],
        'encoded_tags': list(encoded)
    })
    return df_new

def split_data(df, test_size=0.15, val_size=0.15, random_state=42):
    """
    Daten in Trainings-, Validierungs- und Testset splitten.
    """
    # Zuerst Testset abtrennen
    train_val_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state)

    # Dann vom Rest das Validation-Set abtrennen
    val_relative_size = val_size / (1 - test_size)
    train_df, val_df = train_test_split(train_val_df, test_size=val_relative_size, random_state=random_state)

    return train_df, val_df, test_df


def pad_or_crop_melspectrogram(mel_spec, target_width):
    '''bring die melspektogramme mit padding oder cropping alle auf dieselbe größe'''
    # Wenn die Spektrogramm-Breite größer ist als das Ziel, schneiden wir es zu
    if mel_spec.shape[1] > target_width:
        mel_spec = mel_spec[:, :target_width]
    # Wenn die Spektrogramm-Breite kleiner ist, fügen wir Padding hinzu
    elif mel_spec.shape[1] < target_width:
        pad_width = target_width - mel_spec.shape[1]
        mel_spec = np.pad(mel_spec, ((0, 0), (0, pad_width)), mode='constant')
    return mel_spec

def compute_average_width(df):
    '''lade melspektogramme und berechen durchschnittliche Breite'''
    total_width = 0
    count = 0
    for pfad in df["Pfad"]:
        mel_spec = np.load(pfad)  # Numpy-Datei laden
        total_width += mel_spec.shape[1]
        count += 1
    return total_width // count  # Durchschnittliche Breite berechnen

def compute_average_width_new(df):
    '''Lade Melspektrogramme und berechne durchschnittliche Breite'''
    total_width = 0
    count = 0
    for pfad in tqdm(df["Pfad"]):
        mel_spec = np.load(pfad, mmap_mode='r')  # kein 'with'
        total_width += mel_spec.shape[1]
        count += 1
    return total_width // count

def load_numpy(pfad, labels, target_width):
    pfad = pfad.numpy().decode("utf-8")  # Umwandlung des Tensors in einen Python-String
    mel = np.load(pfad)  # Numpy-Datei laden
    mel = pad_or_crop_melspectrogram(mel, target_width)  # Padding oder Zuschneiden
    return mel, labels

def create_dataset(df, BATCH_SIZE, target_width=None):
    '''tensorflow Dataset erstellen'''
    # Berechne einmalig die durchschnittliche Breite
    if target_width is None:
        target_width = compute_average_width(df) //10
    target_width_tensor = tf.constant(target_width, dtype=tf.int32)
    print(f"Target width: {target_width}")

    pfade = df["Pfad"].values
    labels = np.array(df["encoded_tags"].tolist(), dtype=np.float32)

    dataset = tf.data.Dataset.from_tensor_slices((pfade, labels))

    # Lade mit py_function
    dataset = dataset.map(lambda pfad, label: tf.py_function(
        func=load_numpy,
        inp=[pfad, label, target_width_tensor],
        Tout=(tf.float32, tf.float32)
    ))

    # Setze explizit die Shapes, damit TensorFlow nicht verwirrt ist
    dataset = dataset.map(lambda x, y: (
        tf.ensure_shape(x, [96, target_width]),   # Breite ist flexibel
        tf.ensure_shape(y, [50])          # 50 Kategorien
    ))

    # Füge den Kanal hinzu (wichtig für Conv2D)
    dataset = dataset.map(lambda x, y: (tf.expand_dims(x, -1), y))

    dataset = dataset.map(lambda x, y: (
        tf.ensure_shape(x, [96, target_width, 1]),  # <- jetzt vollständige Form
        y
    ))

    dataset = dataset.batch(BATCH_SIZE, drop_remainder=False)
    dataset = dataset.shuffle(buffer_size=200)  # Shuffle der Daten
    dataset = dataset.prefetch(1)  # Prefetch für Performance

    return dataset, target_width
