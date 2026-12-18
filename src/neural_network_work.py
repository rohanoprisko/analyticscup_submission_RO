## importing packages
### packages
from kloppy import skillcorner
from unravel.soccer import KloppyPolarsDataset, SoccerGraphConverter
import polars as pl
from unravel.utils import add_graph_id_column, GraphDataset
import torch
from torch_geometric.loader import DataLoader
from unravel.classifiers import PyGLightningCrystalGraphClassifier
import pytorch_lightning as pyl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from src.function_lib_ac import find_attacking_third_press_team_specific
def create_model(game_oi,coordinates,flat_list, flat_oi):
    dataset = skillcorner.load_open_data(
    match_id=game_oi, include_empty_frames=False,coordinates=coordinates,only_alive=True)
    print(dataset.metadata.teams)
    df = dataset.to_df(engine="polars")
    print(df.head())
    kpd=KloppyPolarsDataset(kloppy_dataset=dataset)
    ###filter based on position here check out the data to see if a position is tagged

    kpd.data= kpd.data.with_columns(pl.when(pl.col('frame_id').is_in(flat_list)).then(pl.lit(1)).otherwise(pl.lit(0)).alias('flag_press_situation'))
    kpd.data= kpd.data.with_columns(pl.lit(game_oi).alias('game_id'))
    kpd.data= kpd.data.filter(pl.col('flag_press_situation')==1)
    kpd.data=kpd.data.join(flat_oi,left_on='frame_id',right_on='nums',how='left')
    kpd.data = add_graph_id_column(kpd.data, by=["period_id", "frame_id"])
    converted= SoccerGraphConverter(
        dataset=kpd,
        label_col="win_fp",
        graph_id_col="graph_id",  
        self_loop_ball=True,
        adjacency_matrix_connect_type="delaunay",
        adjacency_matrix_type="split_by_team",
        label_type="binary",
        defending_team_node_value=0.1,
        non_potential_receiver_node_value=0.1,
        random_seed=42,
        pad=False,
        verbose=False
    )
    return converted.to_pytorch_graphs()

def graphs_pred_model(graphs_by_game,out_path):
    all_graphs = []
    graphs = [g for m in graphs_by_game for g in graphs_by_game[m]]
    print(len(all_graphs), {m: len(gs) for m, gs in graphs_by_game.items()})
    all_graphs.extend(graphs)
    dataset = GraphDataset(graphs=all_graphs, format="pyg")
    print(f"  Generated {len(graphs)} graphs from matches")
    train, test, val = dataset.split_test_train_validation(
        split_train=3,
        split_test=1,
        split_validation=1,
        random_seed=42,
    )
    print(f"Training set: {len(train)} graphs")
    print(f"Test set: {len(test)} graphs")
    print(f"Validation set: {len(val)} graphs")
    ####Parameters taken from work by Joris Bekkers
    # Model hyperparameters
    n_layers = 3
    channels = 128
    drop_out = 0.5
    n_out = 1  # Binary classification
    # Training hyperparameters
    batch_size = 32
    max_epochs = 50
    # learning_rate = 0.001
    # Initialize the Lightning model
    model = PyGLightningCrystalGraphClassifier(
        n_layers=n_layers,
        channels=channels,
        drop_out=drop_out,
        n_out=n_out,
    )
    # Create data loaders
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False)

    print(f"Train loader: {len(train_loader)} batches")
    print(f"Validation loader: {len(val_loader)} batches")
    print(f"Test loader: {len(test_loader)} batches")
    # Set up callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath="models/",
        filename="best-model-{epoch:02d}-{val_auc:.2f}",
        save_top_k=1,
        monitor="val_auc",
        mode="max",
    )

    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        patience=5,
        mode="min",
    )

    # Initialize trainer
    trainer = pyl.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",  # Automatically uses GPU if available
        callbacks=[checkpoint_callback, early_stop_callback],
        log_every_n_steps=10,
    )
    trainer.fit(model, train_loader, val_loader)
    model_path = out_path
    trainer.save_checkpoint(model_path)
    test_results = trainer.test(model, test_loader)
    print(test_results)
    return test_results

def preparing_pred_dataset(game_oi,coordinates,team_num):
    dataset2 = skillcorner.load_open_data(
        match_id=game_oi, include_empty_frames=False,coordinates=coordinates,only_alive=True)
    print(dataset2.metadata.teams)
    # df = dataset.to_df(engine="polars")
    # print(df.head())

    kpd2 = KloppyPolarsDataset(
        kloppy_dataset=dataset2,
    )
    # TEAM = int(kpd2.data["ball_owning_team_id"].drop_nulls().first()) This is generic but not good for this example
    TEAM_INT= team_num
    flat_oi2,flat2,df_starts=find_attacking_third_press_team_specific(game_oi,TEAM_INT)
    kpd2.data= kpd2.data.with_columns(pl.when(pl.col('frame_id').is_in(flat2)).then(pl.lit(1)).otherwise(pl.lit(0)).alias('flag_press_situation'))
    kpd2.data= kpd2.data.with_columns(pl.lit(1).alias('game_id'))
    # kpd2.data= kpd2.data.filter(pl.col('flag_press_situation')==1) ##Doiing this so we get situations which could have led to a ball win but did not.
    kpd2.data=kpd2.data.join(flat_oi2,left_on='frame_id',right_on='nums',how='left')
    kpd2.data = add_graph_id_column(kpd2.data, by=["period_id", "frame_id"])
    kpd2.data = kpd2.data.with_columns(pl.col("game_id").cast(pl.Int32))
    kpd2.add_dummy_labels(by=["period_id", "frame_id"])
    conv_dummy = SoccerGraphConverter(
        dataset=kpd2, label_col="label", graph_id_col="graph_id", self_loop_ball=True,  
        adjacency_matrix_connect_type="delaunay", adjacency_matrix_type="split_by_team",
        label_type="binary", defending_team_node_value=0.1, non_potential_receiver_node_value=0.1,
        random_seed=42, pad=False, verbose=False,
    )
    pred_graphs = conv_dummy.to_pytorch_graphs()
    pred_dataset = GraphDataset(graphs=pred_graphs, format="pyg")
    ####Parameters taken from work by Joris Bekkers
    # Model hyperparameters
    n_layers = 3
    channels = 128
    drop_out = 0.5
    n_out = 1  # Binary classification
    # Training hyperparameters
    batch_size = 32
    max_epochs = 50
    # learning_rate = 0.001
    # Initialize the Lightning model
    model = PyGLightningCrystalGraphClassifier(
        n_layers=n_layers,
        channels=channels,
        drop_out=drop_out,
        n_out=n_out,
        )
    # Set up callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath="models/",
        filename="best-model-{epoch:02d}-{val_auc:.2f}",
        save_top_k=1,
        monitor="val_auc",
        mode="max",
    )

    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        patience=5,
        mode="min",
    )
    trainer = pyl.Trainer(
            max_epochs=max_epochs,
            accelerator="auto",  # Automatically uses GPU if available
            callbacks=[checkpoint_callback, early_stop_callback],
            log_every_n_steps=10,
        )
    # Create data loader for predictions
    pred_loader = DataLoader(pred_dataset, batch_size=batch_size, shuffle=False)
    # Get predictions
    predictions = trainer.predict(model, pred_loader)

    # Concatenate predictions from all batches
    all_predictions = torch.cat(predictions).cpu().numpy()

    print(f"Generated {len(all_predictions)} predictions")
    print(f"Prediction shape: {all_predictions.shape}")
    preds_df = pl.DataFrame({
        "graph_id": [x.id for x in pred_dataset],
        "period_id": [int(str(x.id).split("-")[0]) for x in pred_dataset],
        "frame_id": [int(x.frame_id) for x in pred_dataset],
        "y_hat": all_predictions.flatten(),       
    })
    preds_df = preds_df.sort("y_hat")
    out = kpd2.data.join(preds_df, on=["period_id", "frame_id"], how="inner")

    df = kpd2.data
    # TEAM=kpd2.data['ball_owning_team_id'].first() Same here
    TEAM_STR= str(team_num)
    def attack_dir(team, period):
        gk = df.filter(
            (pl.col("team_id") == team)
            & (pl.col("period_id") == period)
            & (pl.col("position_name") == "GK")
        )
        mx = gk["x"].mean()
        return -1 if mx > 0 else 1 

    periods = sorted(df["period_id"].unique().to_list())

    direction = pl.DataFrame({
        "period_id": periods,
        "dir": [attack_dir(TEAM_STR, p) for p in periods],
    })
    print(direction)                                     
    dir1 = direction.filter(pl.col("period_id") == 1)["dir"][0]
    L = kpd2.settings.pitch_dimensions.pitch_length
    W = kpd2.settings.pitch_dimensions.pitch_width
    return out,dir1,df_starts,df,L,W
