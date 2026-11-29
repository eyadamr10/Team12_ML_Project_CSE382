from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import pandas as pd

from src.config import DATA

H2_URL = (
    "https://raw.githubusercontent.com/afaq-ahmad/"
    "Hotel-booking-demand-Case-Study/master/H2.csv"
)
H2_SHA256 = "6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4"
SOURCE_COLUMNS = (
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateMonth",
    "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth", "StaysInWeekendNights",
    "StaysInWeekNights", "Adults", "Children", "Babies", "Meal", "Country",
    "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "ReservedRoomType", "AssignedRoomType",
    "BookingChanges", "DepositType", "Agent", "Company", "DaysInWaitingList",
    "CustomerType", "ADR", "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
    "ReservationStatus", "ReservationStatusDate",
)
TEXT_COLUMNS = (
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "AssignedRoomType", "DepositType", "Agent", "Company",
    "CustomerType", "ReservationStatus", "ReservationStatusDate",
)
MONTHS = (
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
)


def load_h2(path: Path = DATA) -> pd.DataFrame:
    if not path.exists():
        if path.resolve() != DATA:
            raise FileNotFoundError(f"H2 dataset not found at {path}")
        download_h2(path)

    data = pd.read_csv(path, dtype={column: str for column in TEXT_COLUMNS}, skipinitialspace=True)
    if data.shape != (79_330, len(SOURCE_COLUMNS)) or tuple(data.columns) != SOURCE_COLUMNS:
        raise ValueError("Expected the original City Hotel H2.csv with 79,330 rows and 31 source columns.")

    for column in TEXT_COLUMNS:
        data[column] = data[column].str.strip().replace({"NULL": float("nan"), "": float("nan")})
    month_numbers = dict(zip(MONTHS, range(1, 13)))
    arrivals = pd.to_datetime({
        "year": data["ArrivalDateYear"],
        "month": data["ArrivalDateMonth"].map(month_numbers),
        "day": data["ArrivalDateDayOfMonth"],
    })
    if (arrivals.isna().any() or arrivals.min() != pd.Timestamp("2015-07-01")
            or arrivals.max() != pd.Timestamp("2017-08-31")):
        raise ValueError("H2 arrival dates must span 2015-07-01 through 2017-08-31.")
    if set(data["IsCanceled"].unique()) != {0, 1} or data["ADR"].isna().any():
        raise ValueError("H2 must have complete ADR values and binary IsCanceled labels.")
    return data


def download_h2(path: Path) -> None:
    with urlopen(H2_URL, timeout=60) as response:
        content = response.read()
    if sha256(content).hexdigest() != H2_SHA256:
        raise ValueError("The H2 mirror download failed the checksum check.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(content)
    Path(temporary.name).replace(path)
