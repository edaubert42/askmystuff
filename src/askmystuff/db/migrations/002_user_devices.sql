-- The devices each user said they own: the agent's memory (docs/DESIGN.md, Agent).
CREATE TABLE user_devices (
    user_id text NOT NULL,
    device_id bigint NOT NULL REFERENCES devices (id) ON DELETE CASCADE,
    PRIMARY KEY (user_id, device_id)
);
