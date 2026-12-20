"""Where the data comes from and which columns the project keeps. No third-party imports."""

# The USAID GHSC-PSM Health Commodity Delivery Dataset. The USAID data portal no longer resolves,
# so the project reads the copy saved by the Internet Archive on 29 January 2025.
ARCHIVE_URL = (
    "https://web.archive.org/web/20250129194228id_/"
    "https://data.usaid.gov/api/views/tikn-bfy4/rows.csv?accessType=DOWNLOAD"
)
ORIGINAL_URL = "https://data.usaid.gov/api/views/tikn-bfy4/rows.csv?accessType=DOWNLOAD"
CATALOG_URL = "https://catalog.data.gov/dataset/usaid-ghsc-psm-health-commodity-delivery-dataset"
FULL_FILE_SHA256 = "df9d65337ef30ebf62f32380068d53012975737c366f188cbccb2ddd79b0a83a"
FULL_FILE_ROWS = 43396

RAW_PATH = "data/raw/orders.csv.gz"

# Columns kept from the 104 in the full file. The rest are not used. Many of the dropped columns
# record what happened after the order (stage durations, actual dates, on-time flags) and would
# leak the answer. See docs/design.md.
KEEP_COLUMNS = [
    "ROPOLine",
    "Task Order",
    "Country",
    "Order Type",
    "Fulfillment Method",
    "Transportation Mode",
    "Item Tracer Category",
    "Product Category",
    "Product ID",
    "UOM",
    "Base Unit Multiplier",
    "Framework Contract",
    "D365 Health Element",
    "D365 Funding Source",
    "Estimated Lead Time in Days",
    "Vendor Incoterm",
    "Destination Incoterm",
    "Illustrative Price",
    "Ordered Quantity",
    "Order Entry Date",
    "Requested Delivery Date",
    "Agreed Delivery Date",
    "Latest Actual Delivery Date",
    "Line Delivery Status",
    "Status Name",
]
