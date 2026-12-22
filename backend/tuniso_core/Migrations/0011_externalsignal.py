from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('tunisovereign_core', '0010_telemetryingestrecord_forecast_method_and_more'),
    ]

    operations = [
        migrations.CreateModel(
            name='ExternalSignal',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('source', models.CharField(db_index=True, max_length=64)),
                ('governorate', models.CharField(blank=True, db_index=True, max_length=64)),
                ('payload_json', models.JSONField(default=dict)),
                ('received_at', models.DateTimeField(auto_now_add=True)),
            ],
            options={
                'ordering': ['-received_at', '-id'],
                'indexes': [models.Index(fields=['source', '-received_at'], name='ext_signal_source_idx')],
            },
        ),
    ]
