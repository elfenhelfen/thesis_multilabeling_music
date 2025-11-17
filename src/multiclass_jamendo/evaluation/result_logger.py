import pandas as pd
import os

def log_results_to_csv(results, filename=None):
    import pandas as pd
    import os
    from datetime import datetime

    df = pd.DataFrame(results)

    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"plots/ergebnisse_{timestamp}.csv"

    os.makedirs(os.path.dirname(filename), exist_ok=True)

    if os.path.exists(filename):
        df_existing = pd.read_csv(filename)
        df_combined = pd.concat([df_existing, df], ignore_index=True)
        df_combined.to_csv(filename, index=False)
    else:
        df.to_csv(filename, index=False)

    return df


def print_results(df):
    print("\n📊 Ergebnis-Tabelle:\n")
    print(df.to_string(index=False))
