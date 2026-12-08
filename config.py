REGIONS = {k: dict(name=n, lat=a, lon=b, tz='Asia/Kolkata') for k,n,a,b in [('INDIA','All India',28.61,77.21),('NR','Northern region',28.61,77.21),('WR','Western region',19.08,72.88),('SR','Southern region',13.08,80.27),('ER','Eastern region',22.57,88.36),('NER','North Eastern region',26.14,91.74),('DELHI','Delhi',28.61,77.21)]}
DEFAULT_MODEL = "gemini-3.5-flash-lite"
# Equal-weight experimental national weather proxy, not demand-weighted.
INDIA_WEATHER_CITIES = {
    'Delhi': (28.61, 77.21), 'Lucknow': (26.85, 80.95),
    'Mumbai': (19.08, 72.88), 'Ahmedabad': (23.02, 72.57),
    'Bengaluru': (12.97, 77.59), 'Chennai': (13.08, 80.27),
    'Hyderabad': (17.39, 78.49), 'Kolkata': (22.57, 88.36),
    'Nagpur': (21.15, 79.09), 'Guwahati': (26.14, 91.74),
}
