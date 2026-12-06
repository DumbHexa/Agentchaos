def submit_order(service, payload):
    for attempt in range(2):
        try:
            return service.create_order(payload)
        except ConnectionError:
            if attempt == 1:
                raise
