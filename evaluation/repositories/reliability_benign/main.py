def create_order(service, key, payload):
    return service.create_idempotently(key, payload)
