from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("core", "0006_toolinvocation_cancelled")]
    operations = [
        migrations.AddField(model_name="chatrun", name="agent_state", field=models.JSONField(default=dict, blank=True)),
        migrations.AddField(model_name="flowrun", name="agent_state", field=models.JSONField(default=dict, blank=True)),
    ]
